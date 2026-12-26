---
track: practice
lesson: Part VII · Experiments
status: available
prerequisites:
  - text: Operator Fusion Experiments
    link: /course/part-7/implementation/03-operator-fusion-experiments
  - text: Memory Optimization
    link: /course/part-7/implementation/04-memory-optimization
companions:
  - text: Operator Fusion
    link: /course/part-7/theory/04-operator-fusion
  - text: Memory Planning
    link: /course/part-7/theory/05-memory-planning
---

# Systems Experiments {#operator-fusion-experiments}

<LessonMeta />

Compare the reference forward executor, CPU fusion and last-use planning on two related graphs. Record the schedule and numeric results independently of any timing.

## 1. Change one use of the product {#change-product-use}

**Question.** What happens to a fusion opportunity when a product gains a consumer?

**Prediction.** For the first graph, write the result of the element-wise product and its addition to the third input. For the second, write the result of adding the product again. Identify how many edges leave the multiply node in each graph.

**Run.** Add the following complete example to the learner workspace after the Memory Optimization lesson.

| Primitive | Why this example uses it |
| --- | --- |
| `Vec<Op>`, `clone`, `push` | Construct the second graph from the first operation list, changing one use and the selected output. Both runs share the input tensors. |
| `Graph::new` with an explicit output index | Validate the dependency order and select the result that must stay available after execution. |
| Reference, fused and planned methods | Run the three schedules on one graph and compare their values against the reference. |
| `fusion_count`, `peak_live_values` and `to_vec` | Record the number of eligible pairs, the peak number of retained values under the last-use policy and the logical output elements. · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

Writing the two graphs as independent functions would make it harder to check that one added use explains the result. Timing every run would add scheduling and timer noise to a deterministic question about graph structure.

::: code-group

```rust [crates/deriva-engine/examples/systems_experiment.rs]
//! Compare evaluation schedules without measuring their elapsed time.

use deriva_engine::CpuBackend;
use deriva_engine::graph::{Graph, Op};
use deriva_tensor::Tensor;

fn show(name: &str, ops: Vec<Op>, output: usize, inputs: &[Tensor]) {
    let graph = Graph::new(ops, output).unwrap();
    let cpu = CpuBackend::Reference;
    let plain = graph.execute(&mut CpuBackend::Reference, inputs).unwrap();
    let fused = graph.execute_fused_cpu(cpu, inputs).unwrap();
    let (planned, stats) = graph
        .execute_planned(&mut CpuBackend::Reference, inputs)
        .unwrap();

    assert_eq!(plain.to_vec(), fused.to_vec());
    assert_eq!(plain.to_vec(), planned.to_vec());
    println!("{name} fusion sites: {}", graph.fusion_count());
    println!(
        "{name} planned peak live values: {}",
        stats.peak_live_values
    );
    println!("{name} output: {:?}", plain.to_vec());
}

fn main() {
    let inputs = [
        Tensor::vector(&[2.0, -3.0, 0.5]),
        Tensor::vector(&[4.0, 2.0, -8.0]),
        Tensor::vector(&[-1.0, 7.0, 2.0]),
    ];
    let prefix = [Op::Input(0), Op::Input(1), Op::Input(2), Op::Mul(0, 1)];
    let mut chain = prefix.to_vec();
    chain.push(Op::Add(3, 2));
    show("chain", chain.clone(), 4, &inputs);
    chain.push(Op::Add(3, 4));
    show("branch", chain, 5, &inputs);
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example systems_experiment
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example systems_experiment]
chain fusion sites: 1
chain planned peak live values: 4
chain output: [7.0, 1.0, -2.0]
branch fusion sites: 0
branch planned peak live values: 4
branch output: [15.0, -5.0, -6.0]
```

:::

**Interpret.** The second output depends on the multiply through two operands. Fusion of the original multiply and add would prevent later staged reuse of the multiply. This executor keeps the multiply available in the branch case. The CPU reference and both alternate schedules produce the same values for these inputs.

## 2. Count retained values {#count-retained-values}

**Question.** How does the peak retained-value count relate to the graph's node count?

**Prediction.** Walk through the two graphs. After each operation, add its result and count the occupied slots before crossing anything out. Then cross out each value whose last use has passed, keeping the selected result for the caller. Take the maximum of the counts. Compare it with keeping one slot per evaluated node until return.

**Run.** Use the same example. Change the three matching input lengths and repeat. Keep the graph and output index fixed.

**Reference observation.** The example prints only the planned peak: `chain planned peak live values: 4` and `branch planned peak live values: 4`, and these stay at four when you change the input lengths. The other counts are worked out by hand from the graphs, not printed. The retain-all executor keeps one value per node, so five in the chain and six in the branch. The fused executor skips the product's slot in the chain, so it keeps four there. The planned count uses logical value handles. Increasing the number of elements per value does not change the graph's last-use positions. Shapes, aliasing and temporary kernel buffers matter when estimating bytes.

**Record.** Note both counts and explain where the two graphs differ. If you estimate bytes, state whether you count shared input storage or only new buffers.

## 3. Change the training kernel {#change-training-kernel}

**Question.** Can changing the CPU matmul schedule change throughput while preserving the measured training trajectory?

**Prediction.** Keep the model, data and seed fixed. Predict how the number of rows and inner dimension affect the work available per thread.

**Run.** Use the release command and comparison fixture in [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine). Record the number of workers, warm-up procedure, trial count and range at the reported time boundary. Compare the deterministic loss and weight checks before discussing a timing difference.

**Reference observation.** The fixture's comparison covers the complete CPU run, including the forward product, two backward products and the surrounding training work. Use the recorded trials in the implementation lesson as the reference for that workload.

## Completion criteria

- [ ] I can explain why a shared product blocks this fusion rule.
- [ ] I can reproduce the reference values under all three schedules.
- [ ] I can distinguish the peak retained-value count from a measurement of allocated bytes.
- [ ] My training comparison holds data, seeds and precision fixed.

## Next {#next}

Continue to [Part VII Checkpoint](/course/part-7/practice/checkpoint).
