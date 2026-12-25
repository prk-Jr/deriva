---
track: theory
lesson: Part VIII · Advanced theory 4
status: available
prerequisites:
  - text: Graph Optimization
    link: /course/part-7/theory/03-graph-optimization
  - text: Operator Fusion
    link: /course/part-7/theory/04-operator-fusion
companions:
  - text: Custom GPU Kernels
    link: /course/part-8/implementation-experiments/custom-gpu-kernels
  - text: Automatic Kernel Selection
    link: /course/part-8/implementation-experiments/automatic-kernel-selection
---

# Graph Compilation

<LessonMeta />

A graph describes dependencies between operations. Given that description in advance, an engine can prepare work before the next execution. Graph compilation turns a graph into a plan or executable for a declared target. It has a preparation cost and needs an execution contract to justify what it changes.

## Learning objectives

- Explain the roles of graph capture, validation, rewrite and lowering.
- Analyze when specialization and compilation cost can pay off.
- Identify the behavior a compiled plan must preserve beyond its ordinary output values.

## 1. Represent what the program means {#graph-ir}

**Graph capture** records operations and dependencies in a form the system can inspect before running them. One engine may accept an explicit graph, while another may trace a function on example inputs and need a guard for the path it observed. An **intermediate representation**, or IR, is a program description used between input and output forms of a translation. In a graph IR, operations refer to other values by identity. Shapes, element types and placement rules can be part of this representation. For a teaching example, consider `u = Add(a, b)`, then `y = Relu(u)`. Here `u` names the result of the first operation and an edge connects it to the second. The graph can count uses of `u`, even if no execution has allocated a buffer yet.

Part VII's Rust enum of operations and the validated order form a small graph representation. The executor visits that representation and can plan a limited rewrite. It also selects backend methods for individual operations. The course uses that runner and two scoped experiments. A compiler that accepts arbitrary Rust control flow, emits new code automatically or places tensors across devices would require new interfaces and semantics. Real compiler infrastructures can represent several abstraction levels in one program. MLIR's operations, types and dialects show one such design. [Execution Engines](/course/part-7/theory/01-execution-engines) · [MLIR Language Reference](https://mlir.llvm.org/docs/LangRef/)

## 2. Translate in levels {#lowering}

Start by validating inputs, edges and the contract for effects or failures. Analyses can then determine shape compatibility, use counts and the required lifetime of each value. A **pass** processes the representation to collect facts or change its form. Transformation passes can use those analyses to decide which replacement operations are valid. **Lowering** replaces higher-level operations with lower-level ones that a target implements. Lowering a matrix product to a library call preserves a high-level implementation boundary. Lowering into tiled loops exposes temporary storage, iteration order and bounds checks to the next stage. A GPU plan may instead select a shader and encode input buffers, workgroups and dispatch order.

For the add-and-ReLU example, a compiler could replace two separate launches with a fused kernel if the add result has a single use and the target preserves stated input checks and arithmetic semantics. The manually chosen fused shader in this part tests one lowering candidate. It supplies no automatic graph compiler. If `u` is also an output, fusing the two operations would still need to keep or regenerate the sum for that use. Error ordering matters too. Omitting a node with an invalid shape could remove a failure that Part VII's runner would report. [Part VII rewrite contract](/course/part-7/theory/03-graph-optimization#safe-rewrite) · [MLIR Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)

## 3. Specialize against a recorded assumption {#specialization}

**Specialization** builds a version of a program under restricted assumptions, such as a precise input shape, element type or device. The element type is also called the dtype. Fixed shapes can provide loop bounds and let a plan precompute buffer sizes. A **guard** checks a specialization assumption before use. If one fails, the engine can fall back to the general plan or prepare another version. A cache keyed only by input shape risks reusing a plan compiled for a different device, dtype or numerical contract. A very narrow key can produce many versions and repeated preparation costs, even when a more general plan would suffice.

Let $C$ be one-time preparation time, $T_d$ the time per direct call and $T_c$ the time per compiled call. With $N$ repetitions at a stable shape, compare $NT_d$ with $C+NT_c$. If the compiled call is faster, the break-even point occurs when $N(T_d-T_c)=C$. With hypothetical units of microseconds, $C=80$, $T_d=12$ and $T_c=8$ give a tie at $N=20$. This arithmetic is an illustration. A measurement must state which time includes compilation, transfers, the first launch or only calls with a warm plan. [Reproducible Measurements](../research-foundations/reproducible-measurements)

## 4. Verify the contract at each boundary {#compiler-evidence}

Keep a simple interpreter or reference kernel as a numerical oracle. Test accepted and rejected shapes, an intermediate with multiple consumers, signed-zero or exceptional values where supported, and an invalid node whose failure is observable. For lower-precision execution, compare to the CPU reference under a documented tolerance. A test that checks only the final numbers can miss whether the intended kernel ran. Verify the selected path through dispatch observations or an instrumentation trace. [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine#training-tests)

When measuring a specialized plan, compare the same workload side by side. Separate compile cost from warm execution, and record kernel choice, layout, data type and shape changes. The same arithmetic count can mask different row partitioning or memory behavior. The CPU kernel selection experiment evaluates this limitation of a work-based rule. It is one ingredient in a compiler cost model rather than a general verdict about compilation.

## Common misconceptions

- A valid rewrite over real numbers always preserves behavior in a floating-point program.
- A compiled artifact is valid whenever shapes match, regardless of dtype, device and layout assumptions.
- Timing only a warm compiled plan answers how long the first call will take.

## Knowledge check

**Conceptual.** How does lowering differ from building a graph?

**Mathematical.** In the timing example, what happens at $N=10$ and $N=30$?

**Programming.** Which tests would make an add-and-ReLU fusion guard's single-use condition observable?

**Investigation.** How could you tell whether an apparent speedup came from compilation or a warmer input cache?

::: details Answers

Graph construction records dependencies and meaning. Lowering expresses that meaning using operations or resources the target supports. At $N=10$, the totals are $120$ for direct execution and $160$ with preparation. At $N=30$, they are $360$ and $320$. Include graphs where the sum is shared or itself an output and compare with the interpreter. Control cache and warm-up conditions on both sides, alternate execution order and record first-call and steady-state costs separately.
:::

## Completion criteria

- [ ] I can trace information from capture to validation, rewrite and lowering.
- [ ] I can compute a break-even estimate and name the assumptions it uses.
- [ ] I can design checks that expose changed numerical semantics, discarded failures and the actual dispatched path.

## Next

[Distributed Training](./distributed-training) considers the boundaries between cooperating workers.

New terms from this lesson: [Intermediate representation](/glossary/g-m#intermediate-representation), [Lowering](/glossary/g-m#lowering), [Specialization](/glossary/s-z#specialization).
