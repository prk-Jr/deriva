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
| `check_device` | Verify each operand's owner because submitting a foreign buffer would violate its connection boundary. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| Slice pattern with `let ... else` | Read row and column dimensions only when both operands have rank two. [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| Inner dimension comparison | Require the left columns to equal the right rows because each dot product pairs these axes. |
| `element_count` | Compute the output cells with Part III's checked multiplication. [Matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds) |
| `map_err` | Preserve the specific Part III error by wrapping it in a GPU tensor error. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `check_len` | Enforce the output cap because two admissible inputs can produce an oversized output. |
| `?` | Stop before allocation or dispatch when an ownership, shape, cap, range or grid check fails. |
| `len == 0` | Skip dispatch when either output dimension is zero because there are no cells to compute. [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `k == 0` | Skip dispatch when the shared dimension is zero because each output cell is an empty sum. |
| `allocate` | Produce fresh output storage, which wgpu initializes to zero for either early-return case. |
| `arithmetic_bound` | Enforce the numerical admission limit on each operand before WGSL arithmetic. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `SUBNORMAL_MARGIN` | Add an absolute allowance for rounding around the minimum normal single-precision value. |
| `f64` | Compute the carried bound `4 * k * a_bound * b_bound + margin` on the host with wider arithmetic. At most 2²⁰ terms of magnitude 2⁹⁸ give an exact partial bound of 2¹¹⁸ before the rounding reserve. |
| `TILE` | Share a strip width of eight with the shader's fixed workgroup geometry. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| `groups_for` | Round columns into dispatch x and rows into dispatch y because workgroups divide the output on both axes. |
| `as u32` | Encode dimensions for the shader. After the zero cases, the positive dimensions and valid flat indices fit because the tensor size checks bound their products. |
| `include_str!` | Embed the shader at compilation so job construction needs no runtime file lookup. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `Job` | Bind the cached shader, buffers and workgroup counts. Pass `m`, `k`, `n` as the first three of four uniform words in the order WGSL reads them. |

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
| `var<uniform>` | Share the matrix dimensions with every invocation in the dispatch. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `vec4<u32>` | Match the host's four-word layout so `.x`, `.y` and `.z` hold `m`, `k` and `n`. |
| `array<f32>` | Address dense input and output values using flat row-major indices. |
| `var<storage, read>` | Allow invocations to read both operands while preventing shader writes to them. |
| `var<storage, read_write>` | Allow shader stores to go to the result's fresh buffer. |
| `@workgroup_size(8, 8)` | Assign one 8-by-8 workgroup to one output tile. [Cooperative tiling](/course/part-6/theory/08-gpu-matrix-multiplication#tile) |
| `global_invocation_id` | Select the output cell through its global row and column. |
| `local_invocation_id` | Select the invocation's scratch slot inside its workgroup. |
| `var<workgroup>` | Let neighbors read the entries loaded by other invocations in the same group. [Workgroup storage](/course/part-6/theory/04-gpu-memory-hierarchy#workgroup-storage) |
| `array<array<f32, 8>, 8>` | Store each scratch tile as eight rows of eight values so indexing uses row before column. |
| `start += 8u` | Advance the shared dimension by one full strip per loop iteration. [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `a_col` | Offset the strip by local x because each invocation loads one position in its row of the left operand. |
| `b_row` | Offset the strip by local y because each invocation loads one position in its column of the right operand. |
| Guarded `if` loads | Check each coordinate before reading its row-major address. A valid output row can share a lane with an invalid output column, so the two loads use separate guards. |
| Zero defaults | Fill missing tile entries with zero before a barrier because every lane must participate even when its load falls outside the matrix. |
| `workgroupBarrier()` | Make writes visible before tile reads. The second use waits for readers before the next strip overwrites scratch, and both calls apply to the whole group. [Workgroup barriers](/course/part-6/theory/09-gpu-synchronization#workgroup-barriers) |
| `var total` | Keep each prospective output cell's running total private to one invocation. |
| `+=` | Accumulate the eight products from each strip into the same total. |
| Final `if` guard | Write the result only for a valid output cell after every barrier has been passed. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |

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
| `mod matmul` | Compile the inherent method while keeping its shader constants and module private. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Retain the existing public types and errors so callers keep the same crate-root imports. |
| `#[cfg(test)]` | Keep the isolated hardware diagnostic in test builds only. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Creating a new matrix connection type would require reuploading buffers or inventing sharing between two GPU abstractions. Making the whole module public would expose a path that callers never need to use.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI GPU lessons.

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
| `Tensor::from_vec` | Assign explicit rectangular shapes to known data so swapping an axis changes what the test sees. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| `transpose` | Include a strided host view so the test also exercises upload's logical layout. |
| Modular integer generators | Vary signs and positions while keeping these fixtures small enough for exact comparison, including the case that needs multiple depth strips. [Matrix tails](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-tails) |
| `upload` | Make the fixture resident through the normal checked transfer path. |
| Part III `matmul` | Compute an independent f64 reference so a GPU indexing mistake cannot define the expected result. |
| `mul_scalar` | Produce fractional values to exercise upload rounding before comparison. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `iter()` | Read outputs in logical order even when a reference originated from a view. |
| `zip()` | Pair each GPU value with its CPU counterpart so the test checks every corresponding cell. |
| Absolute-plus-relative tolerance | Allow rounded GPU data a scale-aware error allowance. The absolute term keeps the comparison meaningful near zero. |
| `Tensor::zeros` | Construct zero-sized inputs that exercise both empty output shapes and empty dot products. [Matrix bounds](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds) |
| `usize::MAX` | Use an empty input with a huge axis because the output can overflow during size calculation without allocating huge input buffers. |
| `MAX_ELEMENTS` | Construct a separate cap violation so it is checked independently of arithmetic overflow. |
| `matches!` | Require the expected shape, length, dispatch, arithmetic or ownership error. |
| `#[ignore]` | Require explicit opt-in because these value and validation checks run on a real adapter. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `Gpu::new()` | Use the actual backend and adapter selection so the tests exercise the learner's hardware path. |
| `unwrap()` | Fail an explicitly requested hardware test at the first expected-success call that fails. |

Square or symmetric matrices could let a row/column swap or incorrect right-hand stride pass. A single 8-wide strip cannot exercise reuse of the same workgroup storage in a later strip. Inspecting only a result's shape would miss both classes of shader error.

::: code-group

```rust [crates/deriva-gpu/tests/metal_matmul.rs]
//! Check matrix values, tile tails, and degenerate shapes on the GPU.

use deriva_gpu::{ComputeError, Gpu, GpuError, MAX_ELEMENTS};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
    // The bound must grow with k: eight products of 2^48 add to 2^51.
    let row = gpu
        .upload(&Tensor::full(&[1, 8], (1_u64 << 48) as f64).unwrap())
        .unwrap();
    let column = gpu.upload(&Tensor::ones(&[8, 1]).unwrap()).unwrap();
    let dot = gpu.matmul(&row, &column).unwrap();
    let got = gpu.download(&dot).unwrap().item().unwrap();
    assert_eq!(got, (1_u64 << 51) as f64);
    assert!(got <= dot.magnitude_bound());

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
- [ ] Run the explicit hardware test and verify the zero-inner behavior.

## Next

[CPU/GPU Backend Comparison](./06-cpu-gpu-backend-comparison) uses the same host data to check both backends and expose different timing boundaries.
