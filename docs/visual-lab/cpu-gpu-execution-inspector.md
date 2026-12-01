# CPU/GPU Execution Inspector

Two kinds of work appear throughout deep learning. An **element-wise** operation computes each output from the matching input. A **reduction** combines many values into one, such as a sum. This instrument shows how each can be divided among workers.

::: warning A model, not a measurement
Everything below is an educational model. It contains no timings, and you cannot use it to decide whether a CPU or a GPU is faster. Performance claims need [benchmarks](/workshop/benchmarking). Part V measures CPU operations. Part VI shows how to test and measure GPU execution.
:::

<CpuGpuExecutionInspector />

## The terms

- A **thread** is one sequence of execution. CPU threads in the same process can share memory.
- A **kernel** is the function a GPU runs, once per GPU thread.
- A **block** is a group of GPU threads that can share a small memory and wait for each other. CUDA says *thread block*; WebGPU says *workgroup*.
- **Host** and **device** memory refer to storage accessible to the CPU and GPU respectively. This model shows a copy between separate stores. On some systems the CPU and GPU share physical memory, and an API can make a resource accessible to both.
- A **barrier** is a point that no thread in the block passes until all have reached it.

[Part V, CPU Computing and Parallelism](/course/part-5/theory/01-how-a-cpu-works) explains the CPU concepts. [Part VI, GPU Computing](/course/part-6/theory/01-cpu-vs-gpu-architecture) explains workgroups, transfers and GPU reductions.

## Guided experiments

1. **Uneven chunks.** CPU, element-wise, 10 elements, 4 threads. Predict which elements each thread gets. The chunks have sizes 3, 3, 2 and 2.
2. **Nobody waits for a lock.** In the same setup, check that no output element is written by two threads. *(Rust background: [disjoint output slices](/course/part-5/theory/08-work-partitioning#disjoint-slices).)*
3. **A private partial sum.** Switch to the reduction. Each thread adds to its own partial sum, and the combination happens afterwards. What could go wrong if all threads added to one shared total?
4. **Idle GPU threads.** GPU, element-wise, 10 elements, 8 threads per block. Two blocks launch 16 threads, so 6 have no element. Where does the kernel need a bounds check?
5. **A tree reduction.** GPU, reduction, 8 threads per block. Follow the strides 4, 2 and 1. Why are three steps enough for eight values? What would break without the barrier?
6. **Does the order of addition matter?** The CPU and GPU models add the values in different orders. These small whole numbers give the same sum either way. Floating-point numbers may not. *(Theory: [when adding a small number changes nothing](/course/theory/06-numbers-inside-a-computer#when-adding-a-small-number-changes-nothing).)*

## What the model leaves out

Caches, SIMD, scheduling, memory bandwidth and the cost of starting threads or kernels. Real threads do not advance in matching rounds, and real GPU blocks run in no promised order.
