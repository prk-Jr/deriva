---
track: implementation
lesson: Part VI · Implementation lesson 5
status: available
prerequisites:
  - text: "Reduction Kernels"
    link: /course/part-6/implementation/04-reduction-kernels
  - text: "GPU Matrix Multiplication"
    link: /course/part-6/theory/08-gpu-matrix-multiplication
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
companions:
  - text: "GPU Matrix Multiplication"
    link: /course/part-6/theory/08-gpu-matrix-multiplication
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
---

# Matrix Multiplication Kernel

<LessonMeta />

Each result cell is a dot product between one row of the left matrix and one column of the right. An 8-by-8 group computes up to 64 output cells at once and cooperatively stages the input values needed for eight terms of each dot product.

## Learning objective

Translate row-major addressing to a tiled dispatch and preserve uniform synchronization when the output or the inner dimension ends partway through a tile.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The Part III matrix shape rule and reference implementation | [Part III matrix multiplication](/course/part-3/implementation/05-matrix-multiplication) |
| Global row and column indices, and cooperative tiles | [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices), [cooperative tiling](/course/part-6/theory/08-gpu-matrix-multiplication#tile) |
| Partial tiles and barrier participation | [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails), [uniformity](/course/part-6/theory/09-gpu-synchronization#uniformity) |
| Guarded grid and range bounds | [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic), [matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds) |

## What you will build

Add `src/matmul.rs`, `src/shaders/matmul.wgsl` and `tests/metal_matmul.rs`. Replace `src/lib.rs` in full.

**Overview only.** `gpu.matmul(&a, &b)?` accepts resident matrices of shape `[m, k]` and `[k, n]`, and returns a resident matrix of shape `[m, n]`.

## Step 1 — Validate shape and choose a grid

| Primitive or library API | Why this file uses it |
| --- | --- |
| Device checks, slice-pattern `let ... else`, and inner dimension comparison | Check both owner tokens, enforce rank two, and reject incompatible inner axes. Equal flat lengths would tell us nothing about matrix compatibility. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `deriva_tensor::shape::element_count`, `map_err`, `check_len` and `?` | Keep Part III's checked multiplication and size-overflow semantics. Validate the output cap separately because two admissible input shapes can imply an oversized output. [Matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `len == 0`, `k == 0` and `allocate` | A zero output axis means no cells. Zero inner length with positive output axes means every cell is an empty sum and must contain zero. wgpu initializes new allocations to zero, so both cases are handled before dispatch. [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `arithmetic_bound`, `SUBNORMAL_MARGIN` and f64 bound calculation | Validate each operand and carry a bound of `4 * k * a_bound * b_bound + margin`. With operand bounds at most 2⁴⁹ and at most 2²⁰ terms, the magnitude before rounding is at most 2¹¹⁸. The factor of four leaves headroom for rounded products and sequential accumulation, and the additive allowance covers subnormal rounding. [Matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds), [range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `TILE`, independent `groups_for` calls and `as u32` | Round output columns into the x-axis and output rows into the y-axis. After the zero cases and tensor cap checks, every dimension and valid flat index fits u32 because all corresponding factors are positive and their products are bounded. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| `include_str!` and a `Job` with four uniform words | Pair the fixed geometry and bindings with a cached pipeline. Pass `m`, `k`, `n` in the order read by the shader. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |

Combining zero inner length with an empty output buffer would erase the valid `[m, n]` shape and its zeros. Flattening the entire output into a one-dimensional launch would require translating every invocation back into row and column and change how workgroups cooperate. Accepting arbitrary tensor ranks would introduce batch and broadcast rules beyond the two-dimensional tile.

::: code-group

```rust [crates/deriva-gpu/src/matmul.rs]
//! Tiled rank-two matrix multiplication.

use deriva_tensor::shape::element_count;

use crate::{
    ComputeError, Gpu, GpuError, GpuTensor,
    compute::{Job, SUBNORMAL_MARGIN, arithmetic_bound},
};

const TILE: usize = 8;
const SHADER: &str = include_str!("shaders/matmul.wgsl");

impl Gpu {
    /// Multiply resident row-major [m, k] and [k, n] matrices.
    pub fn matmul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(a)?;
        self.check_device(b)?;
        let (&[m, k], &[inner, n]) = (a.shape(), b.shape()) else {
            return Err(ComputeError::Shape);
        };
        if k != inner {
            return Err(ComputeError::Shape);
        }

        let shape = [m, n];
        let len = element_count(&shape).map_err(GpuError::Tensor)?;
        crate::transfer::check_len(len)?;
        if len == 0 || k == 0 {
            return Ok(self.allocate(&shape, len, 0.0)?);
        }

        let bound = 4.0 * k as f64 * arithmetic_bound(a)? * arithmetic_bound(b)? + SUBNORMAL_MARGIN;
        let groups = [self.groups_for(n, TILE)?, self.groups_for(m, TILE)?];
        let output = self.allocate(&shape, len, bound)?;
        self.run(Job {
            label: "tiled matmul",
            source: SHADER,
            params: [m as u32, k as u32, n as u32, 0],
            inputs: &[&a.buffer, &b.buffer],
            output: &output.buffer,
            groups,
        });
        Ok(output)
    }
}
```

:::

## Step 2 — Fill and reuse each tile

| WGSL primitive | Why this file uses it |
| --- | --- |
| Uniform `vec4<u32>`, read-only `array<f32>` inputs and writable storage output | Pass dense matrix dimensions and arrays to the fixed binding order. The result owns fresh storage. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `@workgroup_size(8, 8)`, `global_invocation_id` and `local_invocation_id` | The global row and column select an output cell. The two local coordinates select the tile entries staged by this invocation. [Cooperative tiling](/course/part-6/theory/08-gpu-matrix-multiplication#tile) |
| Two nested `array<array<f32, 8>, 8>` declarations in `var<workgroup>` | Use row-then-column addressing in each shared tile. Each invocation writes one element to each tile, and its neighbors can then read that contribution. [Workgroup storage](/course/part-6/theory/04-gpu-memory-hierarchy#workgroup-storage) |
| `start += 8u`, `a_col`, `b_row`, guarded loads and zero defaults | Traverse the inner dimension strip by strip. Guard output and inner coordinates before looking up row-major positions `row * k + a_col` and `b_row * n + col`. Missing entries supply the sum identity. [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `workgroupBarrier()` before and after the eight-term inner loop | The first barrier completes the tile loads. The second protects tile values against writes from the next strip until all readers are done. Neither depends on the invocation's coordinates. [Workgroup barriers](/course/part-6/theory/09-gpu-synchronization#workgroup-barriers) |
| Private `var total`, `+=` and a final guarded write | Accumulate the full dot product in each invocation's own state. After every barrier is passed, commit results only at valid output cells. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |

A simple one-invocation-per-cell design could read every term directly from storage and avoid tile synchronization. It would make several neighboring outputs request the same input values through storage. Returning early on the edge would skip tile fills and barriers. An 8-wide tile makes all lane-to-element mappings explicit. A larger tile increases workgroup resources and changes occupancy, so a speed comparison would require a separate measurement.

::: code-group

```wgsl [crates/deriva-gpu/src/shaders/matmul.wgsl]
@group(0) @binding(0) var<uniform> dims: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> a_tile: array<array<f32, 8>, 8>;
var<workgroup> b_tile: array<array<f32, 8>, 8>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = id.y;
    let col = id.x;
    let m = dims.x;
    let k = dims.y;
    let n = dims.z;
    var total = 0.0;

    for (var start = 0u; start < k; start += 8u) {
        let a_col = start + local.x;
        let b_row = start + local.y;
        var a_entry = 0.0;
        var b_entry = 0.0;
        if row < m && a_col < k {
            a_entry = a[row * k + a_col];
        }
        if b_row < k && col < n {
            b_entry = b[b_row * n + col];
        }

        a_tile[local.y][local.x] = a_entry;
        b_tile[local.y][local.x] = b_entry;
        workgroupBarrier();

        for (var i = 0u; i < 8u; i += 1u) {
            total += a_tile[local.y][i] * b_tile[i][local.x];
        }
        workgroupBarrier();
    }

    if row < m && col < n {
        out[row * n + col] = total;
    }
}
```

:::

## Step 3 — Include the matrix module

| Primitive | Why this file uses it |
| --- | --- |
| Private `mod matmul` | Compile the inherent method alongside the existing reduction. The module name and shader constants remain internal. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| Existing exports and test-only probe | Keep the public compute errors, resident types, and the isolated diagnostic available as in prior lessons. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Creating a new matrix connection type would require reuploading buffers or inventing sharing between two GPU abstractions. Making the whole module public would expose a path that callers never need to use.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI Metal lessons.

mod compute;
mod device;
mod elementwise;
mod matmul;
mod reduction;
mod transfer;

pub use compute::ComputeError;
pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};

#[cfg(test)]
mod probe;
```

:::

## Step 4 — Check indices, guards and successive strips

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::from_vec`, transpose, modular integer generators, `upload` and Part III `matmul` | Cross-check row-major indexing with exact mixed-sign values, different matrix widths, and a host view. The larger multi-strip case exercises repeated reuse of shared tiles. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices), [matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `mul_scalar`, `iter().zip()` and absolute-plus-relative tolerance | Use fractional inputs that round during transfer, then compare every f32 result with the independent f64 reference. The absolute term covers reference values near zero. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `Tensor::zeros`, `usize::MAX`, `MAX_ELEMENTS` and `matches!` | Verify the two kinds of empty output, checked output shape overflow, and the element cap without allocating enormous input buffers. Distinguish length and dispatch errors from arithmetic and ownership errors. [Matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds) |
| `#[ignore]`, `Gpu::new()` and `unwrap()` | Require actual Metal execution for the value and validation checks, independent of performance timing. A failed open fails an explicitly requested test. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Square or symmetric matrices could let a row/column swap or incorrect right-hand stride pass. A single 8-wide strip cannot exercise reuse of the same workgroup storage in a later strip. Inspecting only a result's shape would miss both classes of shader error.

::: code-group

```rust [crates/deriva-gpu/tests/metal_matmul.rs]
//! Check matrix values, tile tails, and degenerate shapes on Metal.

use deriva_gpu::{ComputeError, Gpu, GpuError, MAX_ELEMENTS};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a physical Metal adapter"]
fn rectangular_tiles_match_the_cpu_reference() {
    let mut gpu = Gpu::new().unwrap();
    let a = Tensor::from_vec((0..153).map(|i| f64::from(i % 9 - 3)).collect(), &[17, 9])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let b = Tensor::from_vec((0..187).map(|i| f64::from(i % 7 - 2)).collect(), &[17, 11]).unwrap();
    let resident_a = gpu.upload(&a).unwrap();
    let resident_b = gpu.upload(&b).unwrap();
    let result = gpu.matmul(&resident_a, &resident_b).unwrap();
    let host = gpu.download(&result).unwrap();
    assert_eq!(host.shape(), &[9, 11]);
    assert_eq!(host, a.matmul(&b).unwrap());

    for (m, k, n) in [(17, 9, 23), (97, 257, 101)] {
        let a_data = (0..m * k)
            .map(|i| f64::from((13 * (i / k) + 3 * (i % k)) % 17 - 8))
            .collect();
        let b_data = (0..k * n)
            .map(|i| f64::from((5 * (i / n) + 9 * (i % n)) % 19 - 9))
            .collect();
        let left = Tensor::from_vec(a_data, &[m as usize, k as usize]).unwrap();
        let right = Tensor::from_vec(b_data, &[k as usize, n as usize]).unwrap();
        let left_gpu = gpu.upload(&left).unwrap();
        let right_gpu = gpu.upload(&right).unwrap();
        let product = gpu.matmul(&left_gpu, &right_gpu).unwrap();
        assert_eq!(
            gpu.download(&product).unwrap(),
            left.matmul(&right).unwrap()
        );
    }

    let a = a.mul_scalar(0.013);
    let b = b.mul_scalar(0.21);
    let resident_a = gpu.upload(&a).unwrap();
    let resident_b = gpu.upload(&b).unwrap();
    let result = gpu.matmul(&resident_a, &resident_b).unwrap();
    for (got, want) in gpu
        .download(&result)
        .unwrap()
        .iter()
        .zip(a.matmul(&b).unwrap().iter())
    {
        assert!((got - want).abs() <= 2e-6 + 2e-6 * want.abs());
    }
}

#[test]
#[ignore = "requires a physical Metal adapter"]
fn handles_both_kinds_of_empty_product() {
    let mut gpu = Gpu::new().unwrap();
    for (m, k, n) in [(0, 3, 5), (2, 3, 0), (2, 0, 3)] {
        let a = gpu.upload(&Tensor::zeros(&[m, k]).unwrap()).unwrap();
        let b = gpu.upload(&Tensor::zeros(&[k, n]).unwrap()).unwrap();
        let got = gpu.matmul(&a, &b).unwrap();
        assert_eq!(gpu.download(&got).unwrap(), Tensor::zeros(&[m, n]).unwrap());
    }
}

#[test]
#[ignore = "requires a physical Metal adapter"]
fn validates_shapes_output_size_dispatch_and_range() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::ones(&[1, 2]).unwrap()).unwrap();
    assert!(matches!(gpu.matmul(&a, &a), Err(ComputeError::Shape)));
    let b = gpu.upload(&Tensor::vector(&[1.0, 2.0])).unwrap();
    assert!(matches!(gpu.matmul(&a, &b), Err(ComputeError::Shape)));

    let a = gpu
        .upload(&Tensor::zeros(&[MAX_ELEMENTS, 0]).unwrap())
        .unwrap();
    let b = gpu.upload(&Tensor::zeros(&[0, 2]).unwrap()).unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::Transfer(GpuError::TooManyElements(_)))
    ));

    let a = gpu
        .upload(&Tensor::zeros(&[usize::MAX, 0]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::Transfer(GpuError::Tensor(_)))
    ));

    let a = gpu.upload(&Tensor::ones(&[1, 1]).unwrap()).unwrap();
    let b = gpu
        .upload(&Tensor::zeros(&[1, 8 * 65_535 + 1]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::DispatchLimit)
    ));

    let b = gpu
        .upload(&Tensor::full(&[1, 1], (1_u64 << 50) as f64).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.matmul(&b, &a),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let limit = gpu
        .upload(&Tensor::full(&[1, 1], (1_u64 << 49) as f64).unwrap())
        .unwrap();
    let product = gpu.matmul(&limit, &limit).unwrap();
    assert_eq!(
        gpu.download(&product).unwrap().item().unwrap(),
        (1_u128 << 98) as f64
    );
    assert!(matches!(
        gpu.matmul(&product, &a),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    let foreign = Gpu::new()
        .unwrap()
        .upload(&Tensor::ones(&[1, 1]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &foreign),
        Err(ComputeError::Transfer(GpuError::WrongDevice))
    ));

    assert!(matches!(
        gpu.matmul(&foreign, &a),
        Err(ComputeError::Transfer(GpuError::WrongDevice))
    ));
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-gpu
cargo test -p deriva-gpu --test metal_matmul -- --ignored
```

The three matrix tests cover exact and tolerant comparisons, both zero-product forms, and typed rejection of invalid shape, size, axis count, magnitude, or ownership. For `[2, 0]` times `[0, 3]`, the result is shape `[2, 3]` with exactly six zeros. For `[0, 3]` times `[3, 5]`, the result is shape `[0, 5]` with no values. Both cases were exercised on Metal.

## Experiment and debugging

For an input pair of shapes `[9, 17]` and `[17, 11]`, trace invocation `(x = 10, y = 8)` in the last strip. Which input coordinates remain valid? Which other lanes must still reach the barriers? If an incorrect kernel works for square matrices, use different `m`, `k`, and `n` and compare `row * k`, `b_row * n`, and `row * n` against the dimensions of their respective buffers.

## Completion criteria

- [ ] Calculate the grid and describe all three kinds of partial tile.
- [ ] Explain each of the two barriers and why both are outside the edge guards.
- [ ] Run the explicit Metal test and verify the zero-inner behavior.

## Next

[CPU/GPU Backend Comparison](./06-cpu-gpu-backend-comparison) uses the same host data to check both backends and expose different timing boundaries.
