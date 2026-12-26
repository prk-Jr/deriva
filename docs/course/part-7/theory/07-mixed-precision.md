---
track: theory
lesson: Part VII · Theory lesson 7
status: available
prerequisites:
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
companions:
  - text: Execution Backend Abstraction
    link: /course/part-7/implementation/01-execution-backend-abstraction
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
---

# Mixed Precision

<LessonMeta />

A data type chooses which real numbers an implementation can distinguish. A computation can use one type for stored values and another for some operations or accumulations. That is **mixed precision**. Before combining precisions in training, decide which values narrow, which arithmetic runs in which type, and what numerical evidence supports the choice.

## Learning objectives

- Identify the conversion points of the Part VII forward backends.
- Compare finite GPU results with a CPU reference using an absolute and a relative allowance.
- Distinguish lower-precision inference from a mixed-precision training policy.

## 1. Precision, range and representation {#precision-and-range}

Precision describes how finely nearby values can be distinguished. Range describes how large or small a magnitude can be represented. Binary32, Rust's `f32`, has 24 significant binary digits for normal numbers, counting the leading digit. Binary64, Rust's `f64`, has 53. A 32-bit word uses 4 bytes and a 64-bit word uses 8 bytes. A narrower representation can reduce storage and transfers and can lose precision or range. The choice of accumulator also changes available precision during a sum or product. See [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) and [Numerical Precision in Tensor Computing](/course/part-3/theory/09-numerical-precision-in-tensor-computing).

For a concrete conversion, $1+2^{-24}$ is representable in binary64 and rounds to $1$ in binary32 under nearest-even rounding. The next larger binary32 value is $1+2^{-23}$. Widening the result later represents the rounded number exactly in binary64. It cannot recover the lost bit.

Two formats fit in 16 bits. **Binary16** has one sign bit, five exponent bits and ten stored fraction bits, giving eleven significant bits for normal numbers. Its smallest positive normal number is $2^{-14}$. **Bfloat16** has one sign bit, eight exponent bits and seven stored fraction bits, giving eight significant bits for normal numbers. Its smallest positive normal number is $2^{-126}$, as in binary32. Bfloat16 keeps that exponent range by spacing nearby values farther apart than binary16 does at the same normal magnitude. [Google Cloud TPU format comparison](https://docs.cloud.google.com/tpu/docs/bfloat16), [WGSL floating-point evaluation, §15.7.1](https://www.w3.org/TR/WGSL/#floating-point-evaluation).

For example, a gradient of $10^{-8}$ rounds to zero in binary16 under nearest-even rounding. Even with subnormal values enabled, it is below $2^{-25}$, the midpoint between zero and the smallest positive binary16 value $2^{-24}$. The same magnitude stays nonzero in bfloat16, with some rounding. Some hardware flushes subnormals to zero, so the arithmetic contract matters as well as the storage format. [Google Cloud TPU bfloat16 conversion](https://docs.cloud.google.com/tpu/docs/bfloat16), [Mixed Precision Training](https://arxiv.org/abs/1710.03740).

## 2. Locate the precision boundary {#precision-boundary}

The CPU reference and all Part VII training paths use `f64`. The Metal forward backend converts host values when uploading them, computes with resident `f32` values, and widens checked results when making a host tensor. This is a heterogeneous forward comparison with a clear numerical boundary. There is no `f32` backward policy in this system. Using Metal for training would need decisions about the precision and placement of saved tensors, a backward kernel contract and validation of the updates.

A host can scan logical inputs with `is_finite` before narrowing them. The Part VI adapter also bounds magnitudes and carries estimates for arithmetic whose intermediate values must stay finite. Reading out an `f32` result as an `f64` host value also uses a finite-value check. These guards surface invalid data rather than relying on a shader to preserve or recognize NaN. WGSL finite-math rules restrict what portable shader code can guarantee for NaN and infinities. [Part VI numeric bounds](/course/part-6/theory/06-gpu-kernels#range-validation) · [WGSL floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation)

## 3. Set a tolerance for a particular test {#gpu-tolerance}

Let $r$ be the finite reference value, $g$ the finite GPU value widened to the host type, $a$ a nonnegative absolute allowance and $b$ a nonnegative relative allowance. Compare

$$
|g-r|\le a+b|r|.
$$

First reject non-finite comparison values. The absolute term covers near-zero reference values, where dividing by $|r|$ would be unstable or undefined. The relative term scales with the reference magnitude. Values can round when they enter the device, and rounding in each product or sum can affect the result. Check the range and operation depth of the fixture before selecting numbers for $a$ and $b$.

For scale, normal nearest rounding to binary32 near one has unit roundoff $u=2^{-24}$. Each ordinary operation introduces its own error. For calculations on inputs near one, use this scale to estimate how rounding errors contribute to the final result. With more terms, more errors can contribute. With cancellation, a given absolute error in the inputs can be large relative to the small result. In a two-input subtraction, the output can be small even if the operands are large. In a long dot product, more rounded operations affect the same output. A tolerance demonstrated on a short fixture is evidence for that fixture and the tested device, not a universal error bound for arbitrary inputs. The hardware check states its actual tolerances and test magnitudes. CPU training bit comparisons serve a different goal because the compared runs all retain `f64` and the same per-output inner-index order.

## 4. What a training precision policy would need {#training-precision-policy}

A possible mixed-precision system keeps narrow activations but uses a wider accumulator or a wider master copy of its weights. A master copy is the version updated by the optimizer. **Loss scaling** multiplies the loss by a scale factor before backpropagation so the chain rule carries that factor into the gradients. This can preserve small gradients that would otherwise round to zero during narrow backward computation. Divide by the scale in wider arithmetic before the optimizer uses those gradients. Scaling cannot recover values already lost to rounding. The scale can also make some gradients overflow, so a training implementation needs non-finite checks and a policy such as skipping an update and trying a smaller scale. Part VII keeps training in `f64`. [Mixed Precision Training](https://arxiv.org/abs/1710.03740).

## Key ideas {#key-ideas}

- Precision is how finely nearby values can be distinguished; range is how large or small a magnitude can be. `f32` has 24 significant binary digits for normal numbers and `f64` has 53.
- Narrowing can lose bits that widening never recovers: $1+2^{-24}$ rounds to $1$ in binary32.
- Binary16 has eleven significant bits and a smallest positive normal of $2^{-14}$. Bfloat16 has eight significant bits but keeps binary32's exponent range, so a gradient of $10^{-8}$ stays nonzero in bfloat16 and rounds to zero in binary16.
- All Part VII training uses `f64`. The Metal forward backend narrows on upload, computes in `f32` and widens checked results, with finite checks at the boundary.
- Compare finite GPU and reference values with $|g-r|\le a+b|r|$. A tolerance shown on one fixture holds for that fixture and device, not for arbitrary inputs.
- A possible mixed-precision training system keeps narrow activations with a wider accumulator or master copy of the weights. Loss scaling can preserve small gradients but can make some overflow, so training needs non-finite checks.

## Common misconceptions

- Widening a device result recovers the precision lost during upload.
- A relative allowance alone works when the reference is zero.
- A forward f32 path is sufficient evidence for f32 training.

## Knowledge check

**Conceptual.** What happens to a non-finite host input before a Metal kernel runs?

**Mathematical.** For $r=0.002$, $g=0.002003$, $a=10^{-6}$, and $b=10^{-3}$, compare the difference and allowance in real arithmetic.

**Programming.** What must be checked before evaluating the tolerance inequality?

**Investigation.** Choose two matrix products with different common dimensions. Explain why one tolerance justified from the short product may need re-evaluation for the long product.

::: details Answers

The checked boundary returns an input error. The difference is $3\times10^{-6}$ and the allowance is also $3\times10^{-6}$, so the ideal comparison accepts at the boundary. In code, decimal literals may round. Check both observed values are finite. A longer inner dimension allows more rounded products and additions per output, so it can require a different allowance.
:::

## Completion criteria

- [ ] I can trace narrowing, arithmetic and widening.
- [ ] I can justify a finite comparison near zero and at ordinary scale.
- [ ] I can state the training precision boundary.

## Next

[Serialization](./08-serialization) continues the course.

Experiment: [Simulated Reduced-Precision Training](/course/part-8/implementation-experiments/reduced-precision-training) (Part VIII) rounds parameters and gradients to narrower formats during training on the `f64` engine.

New terms from this lesson: [Mixed precision](/glossary/g-m#mixed-precision), [Absolute tolerance](/glossary/a-c#absolute-tolerance), [Relative tolerance](/glossary/n-r#relative-tolerance), [Master weights](/glossary/g-m#master-weights).
