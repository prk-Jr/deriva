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

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="quantization-grid" viewBox="0 0 340 314" role="img" aria-labelledby="quantization-grid-title quantization-grid-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="quantization-grid-title">The quantization grid: rounding inside the range and saturation outside it</title>
    <desc id="quantization-grid-desc">Affine quantizer with scale 0.25 and zero point −3, signed eight-bit codes from −128 to 127. A number line around zero shows reconstructed values −0.5, −0.25, 0, 0.25, 0.5, 0.75, 1 with codes −5, −4, −3, −2, −1, 0, 1. The input 0.375 lies halfway between 0.25 and 0.5: 0.375 divided by 0.25 is 1.5, a tie that rounds to the even integer 2, so the code is −1 and the reconstruction 0.5, an error of 0.125. Below, the whole representable range runs from −31.25 (code −128) to 32.5 (code 127), with 0 at code −3. The input 40 lies beyond it: its code 157 saturates to 127, which reconstructs 32.5, an error of 7.5.</desc>
    <text x="170" y="16" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">s = 0.25, z = −3, codes −128 to 127</text>
    <path d="M10 70L330 70" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="10" y="40" font-size="12" font-weight="600" fill="currentColor">value</text>
    <text x="10" y="104" font-size="12" font-weight="600" fill="currentColor">code</text>
    <path d="M50 63L50 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="50" y="56" text-anchor="middle" font-size="12" fill="currentColor">−0.5</text>
    <text x="50" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−5</text>
    <path d="M94 63L94 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="94" y="56" text-anchor="middle" font-size="12" fill="currentColor">−0.25</text>
    <text x="94" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−4</text>
    <path d="M138 63L138 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="138" y="56" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <text x="138" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−3</text>
    <path d="M182 63L182 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="182" y="56" text-anchor="middle" font-size="12" fill="currentColor">0.25</text>
    <text x="182" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−2</text>
    <path d="M226 63L226 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="226" y="56" text-anchor="middle" font-size="12" fill="currentColor">0.5</text>
    <text x="226" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−1</text>
    <path d="M270 63L270 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="270" y="56" text-anchor="middle" font-size="12" fill="currentColor">0.75</text>
    <text x="270" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">0</text>
    <path d="M314 63L314 77" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="314" y="56" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <text x="314" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">1</text>
    <circle cx="204" cy="70" r="4" fill="currentColor" stroke="currentColor" stroke-width="1.5" />
    <path d="M204 76L204 112L226 112L226 100" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M229.5 104.2L226 100L222.5 104.2" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="10" y="136" font-size="13" fill="currentColor">x = 0.375: 0.375 / 0.25 = 1.5, a tie, rounds to 2</text>
    <text x="10" y="154" font-size="13" fill="currentColor">(even); code 2 − 3 = −1 → 0.5, error 0.125</text>
    <text x="10" y="184" font-size="13" font-weight="600" fill="currentColor">the whole range, and x = 40</text>
    <rect x="20" y="216" width="250.5" height="16" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <path d="M20 212L20 236" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="14" y="208" font-size="12" fill="currentColor">−31.25</text>
    <text x="14" y="250" font-size="12" font-weight="600" fill="currentColor">−128</text>
    <path d="M142.8 212L142.8 236" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="142.8" y="208" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <text x="142.8" y="250" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">−3</text>
    <path d="M270.5 212L270.5 236" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="270.5" y="208" text-anchor="middle" font-size="12" fill="currentColor">32.5</text>
    <text x="270.5" y="250" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">127</text>
    <circle cx="300" cy="224" r="4" fill="currentColor" stroke="currentColor" stroke-width="1.5" />
    <text x="300" y="208" text-anchor="middle" font-size="12" fill="currentColor">40</text>
    <path d="M300 230L300 264L270.5 264L270.5 254" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M274.1 258.2L270.5 254L267 258.2" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="10" y="286" font-size="13" fill="currentColor">x = 40: code 157 is out of range; saturation</text>
    <text x="10" y="304" font-size="13" fill="currentColor">gives 127 → 32.5, error 7.5</text>
  </svg>
  <figcaption>Inside the range the error is at most half a step, 0.125; outside it saturation clips to the nearest end, and the error can be any size. Codes are signed eight-bit integers.</figcaption>
</figure>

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
