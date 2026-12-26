---
track: theory
lesson: Part VIII · Advanced theory 3
status: available
prerequisites:
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
companions:
  - text: Independent Research Projects
    link: /course/part-8/research-projects/independent-research-projects
---

# Quantization

<LessonMeta />

A smaller number format can save storage and memory traffic, at the cost of changing the values a model can represent. Quantization makes that trade-off explicit by assigning a finite set of codes to approximate values. Choosing the encoding, running the computation and measuring the model's quality are separate tasks.

## Learning objectives

- Encode and reconstruct finite values with an affine integer quantizer.
- Distinguish rounding error, saturation and accumulator overflow.
- Design an experiment that measures quality and execution costs under a stated quantization policy.

## 1. Define the encoding {#affine-encoding}

A **quantization scale** $s>0$ gives the distance between adjacent reconstructed values. A **zero point** $z$ is the integer code that reconstructs real zero. An **affine quantizer** uses both a scale and a shift. For finite input $x$, let $\operatorname{round}_{\mathrm{even}}$ choose the nearest integer, resolving exact ties in favor of the even integer. Let $\operatorname{sat}$ restrict the integer to the inclusive code range $[q_{\min},q_{\max}]$. The encoded integer is $q$ and its reconstructed value is $\hat x$.

$$
\begin{aligned}
q &= \operatorname{sat}\!\left(\operatorname{round}_{\mathrm{even}}(x/s)+z\right), \\
\hat x &= s(q-z).
\end{aligned}
$$

For signed eight-bit integers, use $q_{\min}=-128$ and $q_{\max}=127$. The **saturation** step returns the nearest endpoint when the rounded code lies outside that range. Pick the tie rule and the points at which narrowing occurs before comparing implementations. ONNX specifies rounding of the scaled input and a matching reconstruction rule for these operators. [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) · [ONNX DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html)

## 2. Compute rounding and clipping by hand {#quantization-example}

Choose $s=0.25$ and $z=-3$ for signed eight-bit codes. For $x=0$, the code is $-3$ and the reconstruction is $0$. For $x=0.375$, dividing by $s$ gives $1.5$, which rounds to $2$. The code is $-1$ and its reconstructed value is $0.5$. The absolute error is $0.125$.

For $x=40$, the rounded code before saturation is $157$. Saturation yields $127$, which reconstructs $0.25(127+3)=32.5$. Without saturation, ideal nearest rounding gives error at most $s/2$. With saturation, values can exceed that error by an arbitrary amount. A wide scale extends the representable range and makes the steps coarser. A narrow scale gives more resolution around zero and clips more outliers.

## 3. Match granularity and arithmetic to the workload {#quantized-arithmetic}

One pair of scale and zero point per tensor shares a grid across all entries. Per-channel encoding can give each group a grid that fits its own magnitudes. For weights with some very large channels and some small ones, sharing one scale can squeeze the small values into a few codes. Per-channel encoding adds metadata and requires the kernel to apply each pair to the right group.

For a dot product, suppose one scale pair applies to all elements along the reduction. Let $s_a,s_b$ be the two scales, $z_a,z_b$ the two zero points, and $q_{a,i},q_{b,i}$ the codes at index $i$. The dot product of reconstructed values is

$$
s_a s_b\sum_i (q_{a,i}-z_a)(q_{b,i}-z_b).
$$

Subtract the zero points in a wider integer type. With signed eight-bit codes and zero points, a centered operand can be as large as $255$ in magnitude, so one product can reach $65{,}025$. A dot product can then exceed a narrow accumulator even though each stored code fits in a byte. Choose an accumulator width after bounding the reduction, and define how to report overflow or convert the result back to another grid. When a scale varies along the reduction axis, this factoring argument requires separate treatment for each group.

With an implementation in Rust, validate finite inputs, finite positive scales and an in-range zero point before conversion. Decide how to handle division and intermediate range failures. A direct float-to-integer cast could map NaN to an ordinary code and erase its meaning. Checking inputs before conversion keeps that failure visible. Deriva's current CPU training and Metal forward paths use their existing floating-point representations. An integer inference engine would require a new backend contract and its own tests. [Mixed Precision](/course/part-7/theory/07-mixed-precision)

## 4. Separate calibration, quality and speed {#quantization-evidence}

**Calibration** chooses parameters such as the encoded range using representative data. A wider range can protect rare large values, while a narrower range can improve fidelity for frequent values. Hold out a separate evaluation set if calibration depends on data. Compare reconstructed values, an operator's numerical error and a task-quality metric because a small per-weight error may affect downstream decisions unevenly.

An integer storage format can save bytes even if execution reconstructs floats before computing. Assess the cost of conversion, the actual arithmetic used and the end-to-end latency as separate evidence. Quantization-aware training uses a training procedure that models some quantization effects. It introduces additional rules for the forward approximation and gradient treatment. Measure inference first before choosing a training design. [Designing Experiments](../research-foundations/designing-experiments)

## Common misconceptions

- Every rounded code means the same thing regardless of its scale and zero point.
- Saturated values obey the same half-step error bound as in-range rounded values.
- An eight-bit encoding implies an eight-bit accumulator.

## Knowledge check

**Conceptual.** Why can per-channel scaling help with weights whose magnitudes vary across channels?

**Mathematical.** With $s=0.25$ and $z=-3$, what does signed eight-bit quantization reconstruct from $x=-0.625$?

**Programming.** Which checks must precede the float-to-integer conversion in the policy described here?

**Investigation.** What should you measure to distinguish smaller weight storage from faster inference?

::: details Answers

A separate channel scale keeps a large channel from determining the grid used for a much smaller channel. The quotient is $-2.5$, so nearest-even rounds to $-2$. The code is $-5$ and the reconstructed value is $-0.5$. Check that the input and scale are finite, that the scale is positive, that the zero point fits and that intermediate conversion respects the declared range policy. Record encoded bytes, conversion boundaries and latency for the same inputs and workload. Verify the inference implementation actually uses the integer arithmetic claimed in the experiment.
:::

## Completion criteria

- [ ] I can encode and reconstruct a value with a specified rounding rule.
- [ ] I can identify clipping and bound the accumulator required by a dot product.
- [ ] I can design held-out quality and performance comparisons.

## Next

[Graph Compilation](./graph-compilation) shows how a system can prepare an execution plan for a known representation and backend.

Experiment: [Int8 Quantization of the Iris Model](/course/part-8/implementation-experiments/iris-int8-quantization) quantizes the capstone's weights and measures logit error and held-out accuracy.

New terms from this lesson: [Affine quantization](/glossary/a-c#affine-quantization), [Quantization scale](/glossary/n-r#quantization-scale), [Zero point](/glossary/s-z#zero-point).
