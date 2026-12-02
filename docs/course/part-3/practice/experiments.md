---
title: Memory Layout Experiments
---

# Memory Layout Experiments

Each experiment asks a question, has you predict the answer, run it, and record what you saw in your [research journal](/research-notes/).

**Before you start:** finish [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd). Experiments 1–3 use the program `tensor_layout_timing` from [Matrix Multiplication](/course/part-3/implementation/05-matrix-multiplication). The others give a scratch program: save it as `crates/deriva-tensor/examples/scratch.rs`, run `cargo run --release --example scratch`, and delete the file afterwards.

::: warning About the timings
Reference timings were measured on an Apple M3 with Rust 1.99.1, in a release build, as the fastest, median and slowest of seven runs, with other programs running on the machine. The whole program was run twice; tables give the **median** of each run. Your numbers will differ. Compare *ratios* within one run, and trust only differences much larger than the spread between runs. Timings say what happened on this machine; they do not by themselves prove *why*.
:::

Run the timing program:

```bash
cargo run --release --example tensor_layout_timing
```

## Experiment 1 — Rows against columns {#rows-columns}

**Question.** Does adding a row-major matrix's elements column by column cost more?

**Predict.** For `128 × 128` (128 KiB), `1024 × 1024` (8 MiB) and `4096 × 4096` (128 MiB), write down a ratio. On the Apple M3 used here, `sysctl hw.perflevel0.l1dcachesize` reports 128 KiB for the L1 data cache at performance level 0.

::: details Reference results
Milliseconds, median of seven; two runs of the program.

| Size | By rows, run 1 | By rows, run 2 | By columns, run 1 | By columns, run 2 |
| --- | --- | --- | --- | --- |
| 128 | 0.03 | 0.01 | 0.03 | 0.01 |
| 1024 | 1.57 | 0.78 | 1.47 | 1.21 |
| 4096 | 12.01 | 12.68 | 51.56 | 60.07 |

At 128 the times are too small to compare at this resolution. At 1024 the two runs disagree with each other by a factor of two, so they support **no** firm conclusion. At 4096 columns took 4.3 and 4.7 times as long as rows, far beyond the spread. That agrees with the theory of [cache lines](/course/part-3/theory/03-memory-layout-and-strides#cache), once the matrix is much larger than the caches.
:::

## Experiment 2 — What a view costs later {#views-cost}

**Question.** A transpose is nearly free. What does it cost to *use* it?

**Predict.** How much slower is copying a transposed `1024 × 1024` view than a contiguous tensor? And adding one?

::: details Reference results
Milliseconds, median of seven; two runs.

| Operation | Run 1 | Run 2 |
| --- | --- | --- |
| Copy, contiguous | 0.18 | 0.20 |
| Copy, transposed view | 2.79 | 3.13 |
| Add, contiguous + contiguous | 0.33 | 0.39 |
| Add, contiguous + transposed | 5.59 | 6.04 |

The transposed cases took about 16 times as long in these runs. They combine a scattered access pattern with a general iterator that computes each storage position. Experiment 1 and this experiment time different loops. To isolate the iterator cost, compare iterator and flat-slice traversal on the same contiguous data and run separate trials that change only access order.
:::

## Experiment 3 — Loop order {#loop-order}

**Question.** Three loop orders perform the same multiplications. How different are their times?

**Predict.** Rank i, p, j; i, j, p; and j, p, i using the [table of steps](/course/part-3/theory/08-matrix-multiplication#loop-orders). Will 500 and 512 differ?

::: details Reference results
Milliseconds, median of seven; two runs.

| Size | i, j, p | i, p, j | j, p, i |
| --- | --- | --- | --- |
| 128 | 1.76 / 1.63 | 0.28 / 0.28 | 2.12 / 2.17 |
| 500 | 87.84 / 103.73 | 17.09 / 17.57 | 62.24 / 63.98 |
| 512 | 433.14 / 444.21 | 18.23 / 18.72 | 572.05 / 636.25 |

i, p, j was fastest everywhere: about 6 times faster than the definition's order at 128, 5 to 6 at 500 and 24 at 512. At 128, each matrix occupies 128 KiB, and the two inputs and one output occupy 384 KiB together. The timing does not isolate cache misses from opportunities for the compiler to process independent output updates together.

The surprise is 512 against 500. Only 7% more operations, but i, j, p took over four times as long and j, p, i over nine. A column of a 512-wide matrix has elements exactly 4096 bytes apart, a power of two. Caches place lines by some of the address bits, so such columns compete for the same few places (*conflict misses*). That is a plausible explanation; this experiment does not prove it. Part V returns to it. The practical lesson: **do not benchmark only powers of two.**
:::

## Experiment 4 — The cost of sharing {#sharing-cost}

**Question.** What do `Rc`, `Arc`, a whole `Tensor` and a full copy cost to clone?

**Predict** an order of magnitude for each.

```rust
//! Scratch experiment: the cost of sharing and of copying.

use std::hint::black_box;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use deriva_tensor::Tensor;

fn time<T>(name: &str, repeats: u32, work: impl Fn() -> T) {
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(work());
    }
    let ns = start.elapsed().as_nanos() as f64 / f64::from(repeats);
    println!("{name:<22} {ns:>12.1} ns");
}

fn main() {
    let data = vec![1.0; 1_000_000];
    let rc: Rc<[f64]> = data.clone().into();
    let arc: Arc<[f64]> = data.clone().into();
    let tensor = Tensor::vector(&data).reshape(&[1000, 1000]).unwrap();
    for _ in 0..3 {
        time("Rc<[f64]>", 1_000_000, || Rc::clone(black_box(&rc)));
        time("Arc<[f64]>", 1_000_000, || Arc::clone(black_box(&arc)));
        time("Tensor", 1_000_000, || black_box(&tensor).clone());
        time("Vec of 1,000,000", 100, || black_box(&data).clone());
    }
}
```

::: details Reference results
Nanoseconds, in the second and third of three rounds (the first was slower, 5.1, 8.7 and 58.0 for the first three, so it is discarded as warm-up):

| Clone | Round 2 | Round 3 |
| --- | --- | --- |
| `Rc<[f64]>` | 1.7 | 1.7 |
| `Arc<[f64]>` | 3.7 | 3.6 |
| `Tensor` | 41.4 | 41.8 |
| `Vec` of a million `f64` | 130,692 | 140,310 |

These include both the clone and its drop. `Arc` costs about 2 ns more than `Rc`: negligible next to the two small `Vec`s a `Tensor` clone allocates, let alone a copy. Atomic counters can cost more when several threads update the same one; this measures a single thread.
:::

## Experiment 5 — Summation precision {#summation-precision}

**Question.** How do the block size and the number type affect summation error?

**Change** `const BLOCK: usize = 32;` in `summation.rs` to `1`, and run `cargo run --example tensor_summation`. Revert afterwards. Then add `0.1_f32` ten million times in a loop.

::: details Reference results
With `BLOCK` 1, the pairwise error was `1.78e-15` for $n = 100$ and exactly 0 for every other $n$ in the table, against up to `2.33e-10` with blocks of 32. Equal values make it a favourable case: the two halves are nearly identical. All tests still passed. The block exists for speed, which must be weighed against this loss.

Adding `0.1_f32` ten million times gave `1087937`; `f64` gave `999999.9998389754`. Once the `f32` sum is large, its spacing is comparable to 0.1, and every addition is rounded noticeably and in the same direction for long stretches.
:::

## Experiment 6 — The step of a gradient check {#gradient-check-step}

**Question.** Which $h$ makes the gradient check most reliable?

**Predict** using [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is).

```rust
//! Scratch experiment: worst gradient-check error for twelve step sizes.

use deriva_tensor::{Tensor, TensorError, Var};

fn loss(x: &Var) -> Result<Var, TensorError> {
    Ok(x.tanh().try_mul(x)?.sum())
}

fn main() -> Result<(), TensorError> {
    let start = [0.4, -0.7, 1.1];
    let x = Var::new(Tensor::vector(&start));
    loss(&x)?.backward()?;
    let exact = x.grad().expect("x is a parameter").to_vec();

    for exponent in 1..=12 {
        let h = 10f64.powi(-exponent);
        let mut worst: f64 = 0.0;
        for i in 0..3 {
            let at = |change: f64| -> Result<f64, TensorError> {
                let mut moved = start;
                moved[i] += change;
                Ok(loss(&Var::new(Tensor::vector(&moved)))?.value().sum())
            };
            let estimate = (at(h)? - at(-h)?) / (2.0 * h);
            worst = worst.max((estimate - exact[i]).abs());
        }
        println!("1e-{exponent:<2}  {worst:.2e}");
    }
    Ok(())
}
```

::: details Reference results
| $h$ | Worst error |
| --- | ---: |
| `1e-1` | `3.88e-3` |
| `1e-2` | `3.90e-5` |
| `1e-3` | `3.90e-7` |
| `1e-4` | `3.90e-9` |
| `1e-5` | `4.78e-11` |
| `1e-6` | `1.29e-10` |
| `1e-7` | `8.70e-10` |
| `1e-8` | `3.89e-9` |
| `1e-9` | `1.33e-7` |
| `1e-10` | `1.31e-6` |
| `1e-11` | `1.32e-5` |
| `1e-12` | `1.91e-4` |

The error falls a hundredfold per tenfold decrease of $h$, as for any second-order method, until rounding takes over. $10^{-5}$ is best, which is the step used by the gradient tests. Their tolerance of $10^{-7}$ leaves room for larger values.
:::

## Experiment 7 — Accidental broadcasting {#accidental-broadcasting}

**Question.** What does training do if targets have shape `[4]` and predictions `[4, 1]`?

**Predict** the shape of the error, the final loss, and `w` and `b` for data that follows $y = 2x + 1$.

```rust
//! Scratch experiment: fit y = 2x + 1 with targets of two different shapes.

use deriva_tensor::{Tensor, TensorError, Var};

fn fit(target_shape: &[usize]) -> Result<(), TensorError> {
    let x = Var::constant(Tensor::arange(4).reshape(&[4, 1])?);
    let targets = Tensor::vector(&[1.0, 3.0, 5.0, 7.0]).reshape(target_shape)?;
    let y = Var::constant(targets);
    let w = Var::new(Tensor::zeros(&[1, 1])?);
    let b = Var::new(Tensor::zeros(&[1])?);
    for step in 0..=2000 {
        let error = x.matmul(&w)?.try_add(&b)?.try_sub(&y)?;
        let loss = error.try_mul(&error)?.mean()?;
        if step == 2000 {
            println!("targets {target_shape:?}: errors {:?}", error.shape());
            println!("  loss {:.4}", loss.value());
            println!("  w {:.4}, b {:.4}", w.value(), b.value());
        }
        loss.backward()?;
        for p in [&w, &b] {
            if let Some(grad) = p.grad() {
                p.set_value(&p.value() - &grad.mul_scalar(0.05))?;
            }
            p.zero_grad();
        }
    }
    Ok(())
}

fn main() -> Result<(), TensorError> {
    fit(&[4, 1])?;
    fit(&[4])
}
```

::: details Reference results
```text
targets [4, 1]: errors [4, 1]
  loss 0.0000
  w [[2.0000]], b [1.0000]
targets [4]: errors [4, 4]
  loss 5.0000
  w [[0.0000]], b [4.0000]
```

With `[4]`, every prediction is compared with every target. The best answer to that question is to predict the mean of the targets, 4, always. The remaining loss, 5, is their variance. Nothing crashes, and the loss even decreases at first.
:::

## Experiment 8 — Deep graphs {#deep-graphs}

**Question.** The backward pass uses its own stack. Does that make arbitrarily deep graphs safe?

**Predict** what happens with a chain of a million operations.

```rust
//! Scratch experiment: how long may a chain of operations be?

use deriva_tensor::{Tensor, TensorError, Var};

fn main() -> Result<(), TensorError> {
    let n: usize = std::env::args().nth(1).map_or(10, |s| s.parse().unwrap());
    let mut y = Var::new(Tensor::scalar(1.0));
    for _ in 0..n {
        y = y.add_scalar(0.0);
    }
    y.backward()?;
    println!("backward through {n} nodes finished");
    drop(y);
    println!("graph dropped");
    Ok(())
}
```

Run it with a size: `cargo run --release --example scratch -- 100000`, then `1000000`.

::: details Reference results
10,000 and 100,000 nodes: backward and drop both finished. 1,000,000 nodes:

```text
backward through 1000000 nodes finished

thread 'main' (483935) has overflowed its stack
fatal runtime error: stack overflow, aborting
```

(The thread number varies.) `backward` succeeds. *Dropping* the graph fails: releasing the last node drops its parents, which drop theirs, one nested call per node. The limit lies between 100,000 and 1,000,000 here and depends on the stack size and build. Feed-forward training graphs are far shallower. A custom `Drop` that moves parents into a list would remove the limit; it is left out to keep the code focused.
:::

## Recording your results

For each experiment add an entry to your journal: the question, your prediction, what you measured (including the spread), and what you may *and may not* conclude.

## Completion criteria

- [ ] You ran at least five experiments and wrote a prediction before each.
- [ ] You can name one result above that the measurements do **not** explain by themselves.
- [ ] You reverted every change, deleted `scratch.rs`, and `scripts/check.sh` passes.

## Next {#next}

Continue to [Part III Checkpoint](/course/part-3/practice/checkpoint).
