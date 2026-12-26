---
track: theory
lesson: Part VI · Theory lesson 6
status: available
prerequisites:
  - text: Host and Device Memory
    link: /course/part-6/theory/05-host-and-device-memory
companions:
  - text: Element-wise GPU Operations
    link: /course/part-6/implementation/03-element-wise-gpu-operations
---

# GPU Kernels

<LessonMeta />

A kernel turns an invocation ID into a concrete operation on tensor elements. For an element-wise calculation, there is one writer for each result and no reason for one invocation to wait for another. Numerical behavior still depends on what the shader language promises.

## Learning objectives

- Connect a WGSL compute entry point to its host buffers.
- Distinguish a mathematical function from a shader's finite-precision evaluation.
- Explain the three reproduced Metal probe cases and the corresponding mitigations.

## 1. WGSL building blocks {#wgsl-primitives}

The keyword `fn` introduces a shader function, following any attributes. An entry point has `@compute` and a workgroup size so it can be dispatched. `@builtin(global_invocation_id)` supplies a `vec3<u32>`. A vector has named components `.x`, `.y` and `.z`. The suffix in `64u` selects an unsigned `u32` value. `let` binds an immutable value, `var` allows assignment, and `const` can name a compile-time expression. Function arguments use name-then-type syntax and a return type follows `->` when a result is returned.

`array<f32>` at the end of storage describes an array sized by the bound range. A fixed-size array such as `array<f32, 64>` is useful for a workgroup tile. A `struct` collects named fields. In these kernels, a `vec4<u32>` carries four 32-bit words for fields such as counts, an operation tag, and padding. A `for` loop's initializer, condition and increment behave like a C-style counted loop. `if` controls which statements execute. `select(a, b, test)` selects the value of `b` when the boolean is true and `a` otherwise. WGSL evaluates all arguments before `select` chooses a value. Keep both arguments safe to evaluate, or use control flow to guard a potentially out-of-bounds read. `abs`, `max` and `exp` are shader built-ins. [WGSL language and built-in functions](https://www.w3.org/TR/WGSL/#builtin-functions).

Read the entry point of the [element-wise kernel](../implementation/03-element-wise-gpu-operations) in execution order. These ten source lines show the add case. The buffer declarations, helper and other switch cases are omitted.

| WGSL line | What happens here |
| --- | --- |
| `@compute @workgroup_size(64)` | Dispatch groups of 64 invocations along x. |
| `fn main(@builtin(global_invocation_id) id: vec3<u32>) {` | Start the same entry point for each invocation with its own dispatch-wide ID. |
| `let i = id.x;` | Use the x coordinate as the flat tensor index. |
| `if i >= params.x {` | Compare the index with the logical length supplied by the host. |
| `return;` | End an out-of-range invocation before any storage read or write. |
| `}` | The guard ends here. Only valid indices reach the next statement. |
| `switch params.y {` | Pick an operation using the shared tag. |
| `case 0u: { out[i] = a[i] + b[i]; }` | Read two inputs at the same index and write that index once. |
| `}` | Close the switch after the remaining cases in the full source. |
| `}` | Finish this invocation. No invocation depends on another reaching this point. |

An invocation can return early here because this shader has no workgroup barrier or shared scratch. In the [reduction kernel](../implementation/04-reduction-kernels), tail invocations supply zero and still reach each barrier.

## 2. Match host bindings {#bindings}

A **bind group** connects numbered shader resource declarations to concrete resources. A `@group(0) @binding(0)` parameter declaration corresponds to an entry for binding 0 in group 0. A `BindGroupEntry` specifies a number and resource. An inferred layout includes resources statically used by the chosen entry point. In a wgpu 30.0.2 check on Apple M3 Metal, the shader declared bindings 0 and 1 but used only binding 0. Creating a bind group with entry 0 succeeded. Supplying both entries caused a validation error and the default handler panicked because the inferred layout contained one binding. Match the entries to the inferred layout returned by `get_bind_group_layout` or supply an explicit layout if several pipelines deliberately share a resource interface. [WebGPU default pipeline layout](https://www.w3.org/TR/webgpu/#default-pipeline-layout).

A shader module can expose several entry points. A compute pipeline selects one entry point and defines the resource interface for running it. The [element-wise implementation](../implementation/03-element-wise-gpu-operations) shows how the host embeds the WGSL, selects `main` and reuses the pipeline. [wgpu compute pipelines](https://docs.rs/wgpu/30.0.2/wgpu/struct.ComputePipeline.html).

## 3. One output per invocation {#elementwise}

For tensors with the same shape, let $a_i$ and $b_i$ be the two values at logical position $i$. Addition sets $y_i=a_i+b_i$. Multiplication sets $y_i=a_i b_i$. Let $n$ be the logical length. ReLU sets $y_i=\max(a_i,0)$. A tail guard ensures $i<n$ before reading or writing. Every valid $i$ is written exactly once. An empty tensor requires no scalar evaluation. One shader entry point selects the operation using a uniform tag. WGSL's `switch` selects a matching case, with a default case for otherwise unmatched tags. The Rust `#[repr(u32)]` enum specifies the tag representation, and WGSL compares the encoded tag with the corresponding case. Passing the same input handle in both read-only slots for a unary operation keeps a common layout. Individual entry points could specialize the pipeline at the cost of more pipeline objects and resource layouts to track.

The CPU tensor API already supports broadcasting. This stage keeps the GPU inputs compact and the binary shapes equal so the indexing and correctness argument remain visible. Implementing broadcasting in the kernel would need shape/stride parameters or separate broadcast materialization. In-place writes would introduce operand aliasing and lifetime questions for little teaching benefit.

## 4. Shader floating-point contract {#float-contract}

WGSL core uses `f32`, with `f16` available as an optional extension. Wider formatting or storing an output in Rust's `f64` does not change a shader operation's precision. The **finite math assumption** allows implementations to assume that overflow, NaN and infinity are absent during shader execution. A runtime expression that overflows or yields NaN or infinity can produce an indeterminate value. Constant and pipeline override expressions that fail in these ways produce errors during creation. The specification also allows certain arithmetic inputs or outputs to flush subnormals to zero, and allows the sign of zero to be ignored. [WGSL floating point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation).

A host Rust check such as `is_finite` belongs before conversion and dispatch. A post-readback finite check can catch an invalid returned value, but a finite returned value does not prove that every shader intermediate was valid. A shader comparison such as `x != x` cannot substitute for validating the original input in Rust. Exact float equality is appropriate for selected exactly representable fixtures, while other tests need a stated tolerance.

## 5. Conservative magnitude bounds {#range-validation}

Let $a$ and $b$ be conservative bounds on the magnitudes of two inputs. Then the exact magnitude of a sum is bounded by $a+b$ and a product by $ab$. A computation with at most $n$ terms of magnitude $a$ has every exact partial sum bounded by $na$, even when cancellation makes the final sum much smaller. Put headroom around these real-arithmetic bounds before storing an estimate for chained work. A symmetric maximum is easy to inspect, and deliberately loses correlation such as one tensor being the negation of another.

The host caps uploads at magnitude $2^{100}$ and logical tensor length at $2^{20}$. Add, multiply, nonempty sum and nonempty dot products use the stricter operand guard $a,b\le 2^{49}$. Each result carries a conservative estimate in host metadata. Here $S=2^{-126}$, $n$ is the sum's term count, and $k$ is a dot product's depth.

| Operation | Carried bound | Worst case at the input caps |
| --- | --- | --- |
| Element-wise add | $2(a+b)+S$ | About $2^{51}$ carried, with exact magnitude at most $2^{50}$. |
| Element-wise multiply | $2ab+S$ | About $2^{99}$ carried, with exact magnitude at most $2^{98}$. |
| Sum | $2na+S$ | About $2^{70}$ carried, with every exact partial at most $2^{69}$. |
| Matrix multiply | $4kab+S$ | About $2^{120}$ carried, with every exact partial at most $2^{118}$. |

The largest finite `f32` is just below $2^{128}$. A resident result may exceed the original upload cap and still be finite at download. Before a later bounded arithmetic request the host checks its carried estimate again. ReLU carries the input estimate forward. Stable tanh carries the constant estimate 2.

**Worked chain.** Upload two values of $2^{49}$ and multiply them. The exact product is $2^{98}$. The host computes $2\cdot 2^{98}+S$ in `f64`, which rounds to $2^{99}$. If you then pass that resident product to `add`, the host rejects the carried estimate because it exceeds $2^{49}$. The product itself fits `f32`. The admission rule uses metadata, so it can also reject a safe arithmetic operation when the actual values are smaller than their recorded bound.

::: details Why the rounding allowances fit

WGSL specifies correctly rounded addition and multiplication. For an inexact result, either neighboring representable value is allowed. For a normal result the relative allowance $u=2^{-23}$ covers that spacing. Adding an explicit zero in the reduction or the tile leaves a representable normal value unchanged, so normal rounding growth comes from combining real terms.

Along any accumulation path there are at most $2^{20}$ such additions, and $(1+u)^{2^{20}} < e^{1/8}<2$. This gives the factor of two for sums. A dot product allows another factor of two for rounding a product before it is added. A fused multiply-add rounds the combined operation once. [Contracted arithmetic](../theory/08-gpu-matrix-multiplication#matmul-bounds)

A subnormal rounding step can increase magnitude by at most $2^{-149}$, the spacing in that range. Flushing a subnormal to zero does not increase its magnitude. There are at most two inexact operations per real term. Even if each additive error is amplified by the remaining accumulation steps, $2\cdot2^{20}\cdot2^{-149}\cdot2=2^{-127}$ fits below $S$. The cap keeps all these envelopes below the overflow range. [WGSL floating-point accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy)

:::

A per-element preflight for every output could admit more cases but would duplicate work or force readback. Silently clamping large inputs would change mathematical values at the interface. Keeping failures as typed errors makes it possible to distinguish a numeric policy failure from a device setup or mapping failure.

## 6. Evaluate tanh without positive exponentials {#stable-tanh}

Write $\tanh(x)=(e^x-e^{-x})/(e^x+e^{-x})$. If $x$ is nonnegative, divide numerator and denominator by $e^x$ to give $(1-e^{-2x})/(1+e^{-2x})$. For any finite $x$ define $t=e^{-2|x|}$, where $|x|$ is absolute value. Compute $y=(1-t)/(1+t)$, then restore the sign. The exponential argument is at most zero. Its magnitude is within range for accepted uploads and for the largest bounded resident intermediates, even after multiplying by two. In exact arithmetic $t$ is between zero and one, and the denominator lies between one and two.

WGSL expresses the approximation error of `exp(v)`, for an argument $v$, in units in the last place (ULPs), which measure the spacing near the exact result. The allowance is $3+2|v|$ ULPs for `f32`. For $-100$ through $0$, the allowance is at most 203 ULPs, each no greater than $2^{-23}$ because the result is at most one. Below $-100$, the exact result lies in or below the subnormal range, where representable values are spaced $2^{-149}$ apart. Even $|v|<2^{122}$, a conservative cap with the largest resident bounds above, gives error below $2^{-25}$ in that region. This leaves ample room between a rounded denominator and zero, even with approximate evaluation.

When $|x|$ is large, $t$ is tiny and the result approaches magnitude one. The Metal mitigation tests check the saturated result at the given fixtures. Underflow of $t$ does not destroy a small difference needed for the saturated answer. Close to zero, the numerator subtracts two nearby numbers. If the exponential rounds to one for a tiny nonzero input, the numerator becomes zero. Relative error can grow while absolute error stays small. The byte encoding preserves both zero signs. Shader arithmetic may ignore the sign, so the output comparison treats the two zeros as equal. Tests near zero use absolute tolerance. More accurate near-zero evaluation could use a dedicated approximation or an `expm1`-style formulation, but WGSL has no standard `expm1` built-in. The chosen formula addresses the large finite inputs that triggered the original device observation.

## 7. Three observations on Apple M3 Metal {#metal-probe}

The archived probe used wgpu 30.0.2 with Metal on a physical Apple M3 adapter. The host uploaded runtime values and read the output bytes after polling. The following rows summarize distinct observations from that probe.

| Input and shader expression | Observed readback |
| --- | --- |
| Built-in `tanh(50.0)`, `tanh(88.0)`, `tanh(100.0)` | NaN for these positive finite inputs. The same probe returned `-1` for `tanh(-100.0)`. |
| NaN supplied as `x` to `max(x, 0.0)` | `0`. |
| NaN supplied as `x` to `select(0.0, 1.0, x != x)` | The flag was `0`, corresponding to false. |

A separate `exp(100.0)` control returned positive infinity. The real exponential is about $2.69\times10^{43}$, beyond single-precision range.

The result establishes the behavior of these inputs on the recorded stack. The WGSL contract explains why portable program correctness cannot depend on propagation in these cases. WGSL specifies a tanh accuracy allowance that includes behavior inherited from a sinh/cosh expression. Both pieces grow exponentially at large positive inputs. That fact illustrates the numerical risk, while the readback leaves the individual lowering and optimization steps undetermined. Part VI omits an unguarded exponential operation, validates non-finite inputs on the host, and checks large finite tanh values with the bounded formula.

**These are Metal observations.** On another backend Naga emits different shader code, SPIR-V for Vulkan or HLSL for DX12, and a different driver compiles it, so the exceptional rows can differ ([backends and portability](./02-gpu-execution-model#portability)). The probe test asserts only its finite control row: `tanh(1)` within `2e-5` of the CPU value, a false NaN flag and `max(1, 0) = 1`. WGSL allows built-in `tanh` the worse of an absolute error of $10^{-5}$ and the error inherited from `sinh(x) / cosh(x)`; at $x=1$ the absolute term dominates, and the tolerance is twice it. The comparison and `max` of finite values are exact. So the test should pass on any backend that meets the WGSL allowances. [WGSL accuracy](https://www.w3.org/TR/WGSL/) The exceptional rows are printed, never asserted. The course's Linux CI job is set up to print them for lavapipe; this page does not record them. The mitigations above do not depend on those rows: the host rejects NaN and infinity before upload, and stable tanh never evaluates a positive exponential.

## 8. Compare like with like {#comparison}

Use an independent CPU computation to check coordinates and mathematical results. A practical approximate comparison accepts $|g-r|\le A+R|r|$, where $g$ is the GPU value, $r$ a reference value, $A$ the absolute tolerance and $R$ the relative tolerance. Check finiteness first. Absolute tolerance covers small values and cancellation near zero. Relative tolerance scales with result magnitude. Also assert shape and exercise adversarial cases where feasible. If you want to isolate kernel arithmetic from input conversion, use a reference built from the already rounded singles widened back to doubles.

## Key ideas {#key-ideas}

- A WGSL compute entry point turns its `global_invocation_id` into a flat index, guards it against the logical length, and writes each valid output exactly once. One entry point selects the operation with a uniform tag.
- A bind group connects numbered shader resource declarations to concrete resources. Its entries must match the pipeline's inferred layout.
- WGSL's finite math assumption lets implementations assume no overflow, NaN or infinity during shader execution, so validation of the original values belongs on the host before dispatch.
- The host carries a conservative magnitude estimate for each result and checks it again before a later bounded arithmetic request. Because the rule uses metadata, it can reject an operation whose actual values are safe.
- Stable tanh computes $t=e^{-2|x|}$ and $y=(1-t)/(1+t)$, then restores the sign, so the exponential argument is never positive. On the tested Apple M3 Metal stack, built-in `tanh` returned NaN for the positive inputs 50, 88 and 100.
- GPU results are compared with an independent CPU reference using $|g-r|\le A+R|r|$ after a finiteness check.

## Common misconceptions

- **“WGSL `f32` has the same behavior as Rust `f32` for every operation.”** WGSL permits different rounding and finite-math assumptions. The course validates numerical inputs on the host.
- **“A finite result proves every intermediate was finite.”** An operation can hide an earlier non-finite value. The lesson uses bounds on intermediates in addition to checking the result.
- **“A NaN readback identifies the responsible compiler pass.”** It records the observed output for the tested stack. Finding the mechanism requires separate evidence about lowering or execution.

## Knowledge check

**Conceptual.** Why is host-side rejection of NaN stronger than a shader's `x != x` branch?

**Mathematical.** For $|x|=100$, why is the stable tanh calculation finite and very close to magnitude one?

**Programming.** How do you validate the resource layout and test the last logical element in a map?

**Investigation.** Explain what additional evidence would help distinguish an approximate built-in from a transformation by a later compiler or driver stage.

::: details Answers

The host check runs before data enters shader semantics. The exponential uses $-200$, making $t$ extremely small, and the denominator stays at least one. Match resource slots to the entry-point layout and run a case with 65 elements and a 64-wide group. Source-to-shader intermediate output, the actual translated backend shader or compiler diagnostics, and controlled comparisons with modified shader code would narrow the explanation. The original output alone only establishes observed behavior.
:::

## Completion criteria

- [ ] I can identify the entry point and bind each needed input and output.
- [ ] I can connect each probe observation to a mitigation and to the limits of the evidence.
- [ ] I can derive the stable tanh formula and explain a meaningful comparison tolerance.

## Next

[Parallel Reductions](/course/part-6/theory/07-parallel-reductions) continues the course.

New terms from this lesson: [Shader](/glossary/s-z#shader), [Bind group](/glossary/a-c#bind-group), [Finite math assumption](/glossary/d-f#finite-math-assumption), [Subnormal](/glossary/s-z#subnormal).
