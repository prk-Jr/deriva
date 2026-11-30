---
title: GPU Exercises
lesson: Part VI · Practice
status: available
prerequisites:
  - text: CPU/GPU Backend Comparison
    link: /course/part-6/implementation/06-cpu-gpu-backend-comparison
---

# GPU Exercises

Work through each prediction before reading the answer. The exact shape and numerical contracts are in the [kernel theory](/course/part-6/theory/06-gpu-kernels#float-contract).

## 1. Draw the bindings and transfer path

Sketch a host f64 tensor, a packed f32 storage buffer, its resident result, readback staging, and a new host tensor. Add arrows for every transfer. Which call submits work and which events make the result readable?

::: details Answer

Upload converts logical values and submits the queue write. Compute reads the input storage and writes the resident result. Download submits a copy into the staging buffer, asks to map it, waits for the device and receives map completion. The mapped view supplies bytes copied into host-owned memory before unmapping. A new f64 tensor is reconstructed from those f32 values. Consecutive compute passes on one queue can consume resident results without host copies.

:::

## 2. Count work and padding

A flat operation adds two vectors with 130 values each. How many workgroups does `@workgroup_size(64)` need? Name the valid global indices assigned to the final group and count the padded invocations. Then reduce the same length to a scalar.

::: details Answer

Three groups cover indices 0–191. The final group owns valid indices 128 and 129 and 62 padded positions. An elementwise kernel returns before touching storage for those 62 positions. A reduction supplies zeros for them and still executes every barrier. The first reduction pass writes three partials. One more group reduces those partials to one scalar.

:::

## 3. Predict two different empty products

Write the result shapes and counts for `[0, 3] × [3, 5]` and `[2, 0] × [0, 3]`. Then find the output dispatch for nonempty `[9, 17] × [17, 11]` with 8-by-8 tiles.

::: details Answer

The first product is shape `[0, 5]` and has no cell. The second is shape `[2, 3]` with six zero cells because each cell is an empty sum. The nonempty product launches two groups across x and two down y, accounting for 16-by-16 padded output positions. There are three strips in the inner dimension because 17 spans two whole strips and one entry into the third. Every lane in a group reaches the two barriers in each strip.

:::

## 4. Predict and run the numerical checks

Predict the first cell for the example matrices `[[1,2,3],[4,5,6]]` and `[[7,8],[9,10],[11,12]]`. Would you expect the same bit-level comparison to pass after multiplying every left input by `0.013`? For the float probe, explain what the checked path should do with host NaN and large finite inputs.

```bash
cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu
cargo run --quiet -p deriva-gpu --example gpu_compare
cargo test -p deriva-gpu --test metal_elementwise -- --ignored
cargo test -p deriva-gpu --lib observes_raw_tanh_nan_predicate_and_max -- --ignored --nocapture
```

::: details Answer

The first dot product is `1*7 + 2*9 + 3*11 = 58`. The reference execution printed `[58.0, 64.0, 139.0, 154.0]` on both paths. The fractional case can differ because the device rounds inputs to f32 and uses a different arithmetic path. The transfer guard returns an error for host NaN before writing a buffer. Stable tanh saturates near ±1 for sufficiently large finite positive and negative inputs. On the tested Apple M3, raw WGSL tanh gave NaN on several large positive inputs, and the raw NaN predicate flag and max both returned zero for NaN. These measurements are local to that shader and toolchain.

:::

## 5. Follow a carried bound

Upload a scalar `2^49`, multiply it by itself and pass the result to ReLU. Can you feed that output to `gpu.add`? Could you feed it to `gpu.tanh`? Explain why f32 representability is a different question than arithmetic admission.

::: details Answer

The product is `2^98` and remains finite. The carried bound from multiplication is approximately `2^99` and ReLU retains it. Addition requires operand bounds at most `2^49`, so it rejects the operand. Stable tanh admits the resident result and returns 1 for this positive input on the observed adapter. The stricter arithmetic limit leaves room for future intermediate operations and rounding. The test `validates_shape_range_and_ownership` covers this chain.

:::

## Completion criteria

- [ ] Draw the device and host boundaries of one operation.
- [ ] Work out each global and local index in the tail cases.
- [ ] Compare a known exact case before testing rounded inputs.
- [ ] Explain the different roles of device-side arithmetic and host-side admission.

## Next

[Transfer Overhead Experiments](./experiments) measures the boundaries you just identified.
