# Observations & Findings

What experiments have established, each with its evidence. A finding records what was measured, on what machine, and how far it can be trusted. Speculation belongs in [Future Investigations](/research-notes/future).

## F1 — Shrinking the step stops helping at a predictable point

- **Evidence:** [experiment 0001](/research-notes/0001-step-size); macOS (Apple Silicon), Rust 1.99.1.
- **Finding:** for $\sin$ at $x = 1$, the forward error was smallest at $h = 10^{-8}$ (`1.41e-8`) and the central error at $h = 10^{-5}$ (`1.11e-11`). At every smaller sampled step, each method had a larger error than its own minimum.
- **Consistent with theory:** the best steps match $\sqrt{\varepsilon}$ and $\sqrt[3]{\varepsilon}$ ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)).
- **Limits:** one function at one point; decade steps only.

<span id="f2-—-the-central-difference-is-first-choice-away-from-domain-edges"></span>

## F2 — The central difference was more accurate on the tested smooth functions

- **Evidence:** experiment 0001; the integration tests `central_difference_beats_forward_difference_at_the_same_step` and the order-of-accuracy tests.
- **Finding:** At the step used by the integration test, the central difference was more accurate for each test function. In the separate sine sweep, the ratio of the minimum forward error to the minimum central error was about 1,270.
- **Limits:** the central difference needs $x - h$ inside the domain, which fails at $\sqrt{x}$ when $x = 0$.

<span id="f3-—-the-best-step-grows-like-not-like"></span>

## F3 — The best observed forward step increased across three sine inputs

- **Evidence:** [practice experiment 2](/course/practice/numerical-accuracy-experiments#experiment-2).
- **Finding:** for $\sin$, the best forward step was `1e-8`, `1e-7` and `1e-6` at $x = 1$, $100$ and $10000$. These three sampled minima are consistent with a square-root scaling heuristic. The local derivatives and the rounding of both the perturbed input and the function evaluations can change where the minimum occurs.
- **Limits:** decade steps only, one function. The common rule $\sqrt{\varepsilon}\max(1, |x|)$ is more conservative.

## F4 — Correcting the denominator is not a fix

- **Evidence:** [practice experiment 5](/course/practice/numerical-accuracy-experiments#experiment-5-—-does-dividing-by-the-realised-step-help).
- **Finding:** dividing by `(x + h) - x` instead of `h` was better at some steps and worse at others. Both formulas still subtract nearby rounded function values. This comparison did not isolate the contributions of cancellation and input rounding.

<span id="f5-—-transcendental-functions-differ-across-platforms-in-the-last-bit"></span>

## F5 — Different sine implementations can give different derivative estimates

- **Evidence:** the same central difference printed `0.540302215817745` in Rust on macOS and `0.540302215817690` in Node.js (V8).
- **Finding:** Rust gives `f64::sin` unspecified precision, and ECMAScript allows an implementation-approximated `Math.sin` result. Subtraction followed by division by a small step can amplify differences in the evaluated sine values ([Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits)).
- **Consequence:** cross-platform comparisons of numerical results use tolerances. The visualization tests do exactly that.

## Part II findings

Measured on Apple Silicon, Rust 1.99.1, debug build unless stated. Code: the Part II lessons plus scratch programs.

### Questions answered

1. **Does forgetting `zero_grad` make training fail?** Not reliably. Neuron (target -0.5): stuck at loss 0.25. XOR 2-4-1, rate 0.5, 200 steps, seed 7: loss 1.89e-3 with, 0 (rounded) without, largest parameter 2.296 vs 94.861. Seeds 1–10: 9 solved either way. One task, one rate.
2. **How deep can a graph be?** 8 MB main stack, addition chain. Sort: 80,000 worked, 160,000 overflowed (debug and release). Drop: 10,000 worked, 20,000 overflowed (debug); 160,000 worked, 320,000 overflowed (release). Only these depths were tried.
3. **Is AD accurate in tanh's tails?** Gradient at 18: 8.881784e-16 vs 9.278091e-16 from 1/cosh². At 20: 0 vs 1.699342e-17. Central differences return 0 at both, so gradient checking misses it.
4. **Do the tests detect wrong traversal?** Initially no. Root-first order passed every test, because the targeted test used one lucky operand order. After testing both orders exactly one test catches it.

### Future investigations

- Iterative `Drop`.
- Arena vs `Rc`, benchmarked.
- Computing tanh's derivative without cancellation.
- Property-based gradient checks; test threads' smaller stacks.

## Part III findings

### Research questions (Part III)

Apple M3, Rust 1.99.1, release build, other programs running. Full tables: `/course/part-3/practice/experiments`.

- **Access order.** Column sums of 4096×4096 took 4.3 and 4.7 times as long as row sums (two runs). At 1024 the runs disagreed: no conclusion.
- **Loop order.** i,p,j against i,j,p: about 24 times faster at 512, 5 to 6 at 500. Conflict misses are a hypothesis, not established.
- **Views.** Copying or adding a transposed 1024×1024 view took about 16 times as long; iterator overhead and access order are not separated.
- **Summation.** n = 10^7 copies of 0.1: naive 1.61e-4, pairwise 2.33e-10, Kahan 0.
- **Gradient-check step.** Best at h = 1e-5 (4.78e-11) for sum(x tanh x).
- **Test quality.** The recorded Part III campaign detected all 21 of its hand-made mutations. An independent review still found a defect no test covered (relu's gradient at NaN), now fixed.

Future: incremental strided iterator; power-of-two sizes; iterative `Drop`.

## Part IV findings

### Numerical and experimental boundaries established in Part IV

- **Derived:** a shared finite row shift cancels from log-softmax, so treating the maximum as a constant needs no max-gradient primitive. The resulting class gradient is `(probability - one_hot) / batch_size`; see [the derivation](/course/part-4/theory/05-loss-functions#gradient). Runtime gradient checks and edge-case evidence belong to the implementation report.
- **Checked against primary sources:** Xavier's original uniform initialization and the course's normal variant share a variance, not a sampling distribution. The He argument concerns a rectifier's second moment under symmetry assumptions. Adam uses bias-corrected gradient moments. Sources and checked sections are in the [bibliography](/reference/bibliography).
- **Design boundary:** evaluation avoids backward but still builds a temporary graph; early stopping restores parameter values only. These choices support inspection but must not be described as a no-grad execution context or complete training-state checkpoint.
- **Sampling boundary:** a fixed seed repeats a fixed generator call sequence, while multiply-high finite-bit index selection has small bias and normal-sample arithmetic can vary across platforms. One seed cannot establish an optimizer or initialization's general effectiveness.

Future investigations: a dedicated numerically accurate sigmoid operator for extreme tails; indexed class-loss selection rather than a dense one-hot mask; explicit parameter groups and tied-weight identity deduplication; stronger unbiased sampling; robust extreme-range feature statistics; a no-grad context; complete training-state checkpoints. These are questions, not implemented course features.

## Part V findings

### Part V research findings

### Questions answered by the lesson design

1. **Can ownership remove the need for output locks?** Yes. Inputs are immutable shared slices; each worker owns a disjoint mutable output region. `thread::scope` bounds borrowed lifetimes. This is a language/API proof, separate from any speed claim. A cache line can still cross disjoint regions, so race freedom does not imply absence of false sharing.
2. **Can worker count change without changing a sum's arithmetic tree?** Yes. Fix input chunk boundaries and pairwise chunk/final combines, collect indexed partials in order and vary only scheduling. This defines build/platform arithmetic grouping, not exact real arithmetic or NaN-payload reproducibility. It can differ from Part III's whole-array grouping.
3. **Does first-equal maximum need order?** Yes. Numeric equality merges positive and negative zero, but their sign is observable. Ordered chunk partials and a first-equal fold preserve the earliest logical tie. A scheduler-defined merge must not silently weaken that contract.
4. **Are the visual lab and scoped implementation the same partition algorithm?** No. Ten elements/four workers are 3,3,2,2 in the balanced schematic and 3,3,3,1 in ceiling-sized scoped chunks. Both are valid covers; the theory explicitly teaches the difference. The model does not simulate caches, instructions, bandwidth or Rayon work stealing.
5. **Does a packing or SIMD-inspired source transformation prove speed?** No. Packing adds preparation and scalar independent accumulators do not prove vector instructions. Correctness, generated-code inspection and controlled timing answer different questions.

### Measured evidence boundary

Three benchmark processes ran a precompiled executable after other heavy work was paused. The [benchmark lesson](/course/part-5/implementation/05-benchmarking-cpu-execution) records the commands, environment, ten samples per case, 100 ms warm-up target, 200 ms measurement target and observed spread. The synchronization demonstration used different workloads, so it is excluded from the performance comparison.

The recorded benchmark summaries show substantial variation: `sum/rayon4` point estimates span 60.395 to 618.02 microseconds across the three runs; the corresponding sequential estimates span 86.607 to 108.61 microseconds. These are observed summary entries, not a new run by this author. The spread prevents a universal parallel-sum speed claim. The packed matrix and map rows likewise require their boundaries and variation to remain visible. The workshop links the full measured record instead of replacing it with selected favorable numbers.

### Derived examples, not measurements

- Three `f64` map values have 48 logical bytes for one read/one write each.
- A 256-by-64 `f64` panel holds 131072 bytes, or 128 KiB of payload; no cache-fit claim follows.
- A 4-by-8 output tile has 32 accumulators; those are not necessarily 32 registers.
- A hypothetical serial fraction 0.2 with four ideal workers yields speedup 2.5, ignoring overhead.
- A 5-by-9 output occupies four 4-by-8 tile positions with only 45 valid outputs written back.

### Remaining investigations

Longer and more varied timing campaigns are needed before tuning chunk/dispatch/tile policies. Assembly inspection could establish what a particular compiler/target emitted. Hardware counters could test a cache explanation. Cold versus reused inputs, input-dependent work, other worker counts and other machines are separate experiments. Native BLAS comparisons require an explicit linking and nested-thread policy. Parts VI–VIII give separate GPU and backend-dispatch experiments. They do not extend the scope of this CPU timing campaign.

## Part VI findings

### Which floating-point behaviors were reproduced on Metal?

On 2026-11-30 a WGSL probe ran on the Apple M3 integrated GPU using Metal on macOS 26.6.2 (25G83), Rust 1.99.1, wgpu 30.0.2 and pollster 1.0.1. The host uploaded the inputs as `f32` values and read the shader results back from a GPU buffer. The built-in `tanh` returned NaN at 50, 88, 100, 1e30 and positive infinity. The negative control `tanh(-100)` returned −1. For a NaN input, both `max(x, 0.0)` and the flag `select(0.0, 1.0, x != x)` returned zero. A separate `exp(100)` control returned positive infinity.

The results apply to this source and stack. The finite math assumption describes what portable programs can rely on. It cannot attribute the individual outputs to a specific compiler pass. The [GPU Kernels theory lesson](/course/part-6/theory/06-gpu-kernels#metal-probe) explains the evidence alongside the host guards and stable tanh formula.

### Follow-up investigations

Trace the shader translation and backend compilation stages under controlled source changes to isolate the observed built-in behavior. Test distinct backends on their native hardware. When studying performance, vary shape and resident reuse separately and distinguish host completion timings from optional device timestamps.

## Part VII findings

### What does a second consumer change?

In the Part VII [fusion experiment](/course/part-7/practice/experiments#change-product-use), the reference, fused and last-use executors produced `[7.0, 1.0, -2.0]` for the chain. One pair was eligible for fusion. Adding a second consumer produced `[15.0, -5.0, -6.0]` with no eligible pair. Both planned schedules peaked at four retained logical values. The two checks measure distinct effects. Sharing blocks a rewrite even when it does not increase this particular peak.

### What changed in the CPU training comparison?

The [training experiment](/course/part-7/implementation/06-integrated-training-engine) compared the same fixed model and dataset with the sequential tensor reference and Part V ParallelPacked. Across 21 paired trials on Apple M3 with four Rayon workers, the medians were 15.627 ms and 13.966 ms. The respective measured ranges were 14.051–24.589 ms and 11.119–17.160 ms. Every timed pair matched for loss bits and saved model bytes. ParallelPacked combines differences in packing, traversal and scheduling. The intervals characterize the complete measured training and evaluation call for this workload.

### Future investigations

Measure the three products separately to distinguish packing from scheduling costs. Compare the measured retained-slot count with actual resident allocations for graphs with aliased inputs. Add deliberately varied shape and cancellation cases before generalizing the Metal comparison tolerance.

## Part VIII findings

### Does equal estimated work predict the same measured choice?

The [CPU selection experiment](/course/part-8/implementation-experiments/automatic-kernel-selection#cpu-selection-measure) observed the same automatic selection, ParallelPacked, for two shapes with 524,288 scalar products. The many-row shape had two independent row blocks and favored ParallelPacked in all three processes. The few-row shape had one block per depth pass and changed its winner. The threshold case also changed winners with only one row block. Timings for those one-block cases include parallel-path overhead and timing variation even though there is no concurrent row work. The comparison also varies inner dimension and operand size, so it does not isolate a cause for the timing differences.

### What did the custom shader demonstrate?

The [Metal experiment](/course/part-8/implementation-experiments/custom-gpu-kernels) compares a custom fused add and ReLU with the staged GPU route and an independent CPU reference. It checks error behavior and a partial workgroup. The lesson traces the source to show one dispatch in place of two and the removal of an intermediate tensor buffer. The experiment measured numerical agreement, with no dispatch-duration measurements.
