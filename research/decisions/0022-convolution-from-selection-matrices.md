## 0022: Build convolution from constant selection matrices, without new autograd operations

- **Status:** Accepted
- **Release:** Part IX
- **Date:** 2026-12-26

(Number to be assigned by the coordinator; 0020 is the next free number in `research/decisions/` at the time of writing.)

### Context

Part IX adds convolutional networks. The tensor engine from Part III, reprinted in Part VII, differentiates `matmul`, `reshape`, `transpose`, element-wise operations, `sum_axis` and `relu`, each verified against finite differences. It has no convolution, gather, scatter or max operation. Libraries compute convolution with dedicated operations (im2col by copying with a col2im backward, direct loops, FFTs, Winograd's algorithms), each with its own backward rule. The course rule is that lessons never change earlier crates without a milestone that justifies it, and that every gradient a learner relies on is verified.

### Decision

Add a crate `crates/deriva-vision` (depending on `deriva-tensor`, `deriva-nn`; `deriva-core` for tests only) and change no existing crate or lesson.

- **Patch extraction is a product with a constant 0/1 selection matrix** $S$ (`[H·W, P·k²]`, one 1 per column, a zero column for padding), stored by the layer as `Var::constant`. One $S$ serves every channel: images are rows in channels-first order, so `reshape([B·C, H·W])` gives one channel per row without copying.
- **Convolution** is `reshape`, `matmul(S)`, `reshape`, `transpose(1, 2)`, `reshape`, `matmul(W)`, `try_add(b)`, `reshape`, `transpose(1, 2)`, `reshape`, so its backward pass is Part III's rules; the image gradient is the product with $S^\top$ (a scatter with addition).
- **Average pooling** is a product with a constant `[H·W, P]` averaging matrix. Global average pooling is a window the size of the map.
- **Layers keep Part IV's contract**: `Layer` implementations taking and returning rank-2 batches (one image per row), so `Sequential`, the losses, `fit` and the optimizers work unchanged.
- **Max pooling is not provided.** The theory explains two constructions from existing operations ($a + \operatorname{relu}(b-a)$, or a constant argmax mask with `sum_axis`); the checkpoint asks the learner to build the second.
- **Data** are seeded synthetic $8 \times 8$ images of four 5-pixel shapes generated in code; no download, no licence.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| A convolution operation in `Op` with its own backward rule | Fast and memory-light, but changes the Part III engine, needs new gradient tests and a reprint of `autograd.rs` and `backward.rs`. |
| Gather/scatter operations (im2col by copying) | The standard construction; still a change to the engine with two new rules. A natural future milestone. |
| A selection matrix over all channels | No transposes for the patches, but $C^2$ times larger (64 times for the capstone's second layer). |
| Channels-last rows | The reshape to one channel per row would need a transpose and a copy in every layer. |
| Rank-4 tensors `[B, C, H, W]` | Natural, but incompatible with `Linear`, the losses and `Dataset`, which take rank-2 batches. |
| Max pooling in the network | Needs a non-linear construction with a data-dependent mask; average pooling keeps the network a composition of constant linear maps and `relu`. No accuracy claim either way. |
| A real image dataset (digits) | Download, file format and licence; positions not controlled, so the translation test would need extra work. |

### Consequences

- Every gradient in Part IX comes from verified rules; the crate's own tests compare the layer with an independent loop and check gradients by finite differences.
- Cost: $S$ has $HW \cdot P k^2$ entries (quadratic in the pixel count). Measured with 64 channels, the product was 4 to 97 times slower than copying patches with a loop for sides 8 to 32 (release, Apple Silicon); a $224 \times 224$ image would need about 181 GB. `Var::matmul` also computes a discarded gradient for the constant $S$ in every layer whose input needs a gradient. The approach is a teaching device for small images only; the theory says so and names the methods libraries use.
- NaN: $0 \times \text{NaN}$ makes one NaN pixel spoil every output of its image (not only covering windows); other images stay finite. Documented and tested.
- The capstone needs `cargo run --release` (about 2 s against more than a minute in debug); its trained numbers depend on `ln`, `cos` and `exp`, so its output block and the shape example's are `Output of (macOS):`.
