---
track: theory
lesson: Part VII · Theory lesson 1
status: available
prerequisites:
  - text: GPU Kernels
    link: /course/part-6/theory/06-gpu-kernels
companions:
  - text: Execution Backend Abstraction
    link: /course/part-7/implementation/01-execution-backend-abstraction
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
---

# Execution Engines

<LessonMeta />

A matrix product names a result. It leaves open the loop order, the processor, and where the input numbers will live during evaluation. An **execution engine** turns that operation and its dependencies into calls that produce values. An execution **backend** supplies the calls for a particular representation and device.

## Learning objectives

- Describe what the execution engine coordinates and what the numerical kernels do.
- Explain the transfer and error boundaries of a forward backend.
- Trace the selected CPU matmul kernel from training forward to both backward products.

## 1. Separate the sequence from its numerical work {#engine-roles}

Consider a prediction `ReLU(XW)`. The runner submits a matrix product before it submits a ReLU. The backend implements the two operations on its own values. The kernel is the routine that performs the arithmetic. This separation lets the same small model description exercise several implementations, and it gives the course a natural way to compare a candidate backend with the CPU `f64` reference.

The runner must also decide when a value enters or leaves the backend. A host tensor can provide the input to a CPU product directly. The Metal path uploads and narrows it first. A well-defined boundary lets the caller identify conversion and transfer costs separately from arithmetic.

## 2. State the forward backend contract {#backend-contract}

The Part VII forward plan accepts host tensors and returns the selected output as a host tensor. It uses a CPU reference, supported Part V kernels, or the checked Part VI Metal operations. The runner keeps the backend values inside the plan. On Metal a chain can pass a resident value between operations until the final readback. Shape rules, numerical support and capability failures belong in the contract.

| Question | CPU reference | Metal |
| --- | --- | --- |
| What represents an intermediate? | The existing `f64` `Tensor` | A device-associated `f32` buffer handle |
| How do inputs enter? | A tensor handle can share storage | Upload checks logical elements and converts them |
| What comparison justifies a result? | Reference semantics | A bound justified for the tested input and operation |
| What happens for a non-finite input? | The existing operations handle non-finite values individually. For example, ReLU propagates NaN and maps negative infinity to zero. | The host returns an error before submitting that input |

This interface is forward-only. It can organize inference and reproducible experiments while the Metal implementation retains its device and numerical guards. Compare [the Part VI transfer contract](/course/part-6/theory/05-host-and-device-memory#resident-tensors) and [Part VII precision boundaries](./07-mixed-precision#precision-boundary).

## 3. Dispatch in Rust {#dispatch-in-rust}

A trait expresses what the runner can ask for. A trait **associated type** gives a name to a type chosen by the implementation. For example, the CPU backend can fill the trait's value type with `Tensor`, while Metal fills it with its resident value. A generic runner compiles against the chosen type. A call that borrows the backend with `&mut` permits state updates such as preparing a device pipeline while retaining a single caller for the operation.

A common enum that stored both CPU and GPU value variants would allow one erased type to hold either value, but would push backend/value mismatch checks into individual operations. A trait with an associated value type makes that relationship part of the signature. The CPU method list is finite, so an enum and an explicit `match` express the choices within the CPU backend. [Associated types in the Rust Reference](https://doc.rust-lang.org/reference/items/associated-items.html#associated-types)

Errors describe where the boundary was crossed. A shape error tells the user the mathematical call is invalid. A device error tells the user that the chosen execution environment could not carry out the call. A single Boolean result would erase information needed to distinguish the two.

## 4. Route only training matmuls {#cpu-training-dispatch}

Let $A$ and $B$ be the two matrices in $C=AB$. Let $G$ have the shape of $C$ and contain the derivatives of the scalar loss with respect to entries of $C$. Backward needs $GB^\mathsf{T}$ for $A$ and $A^\mathsf{T}G$ for $B$. The superscript $\mathsf{T}$ swaps rows and columns. The numerical difference in Part VII is the route taken by these three products. They can call the Part III reference or a Part V kernel. Graph construction, saved tensor values, gradient accumulation, data shuffling, other operations and optimizer arithmetic stay on the existing CPU `f64` path. [Derivation of the two backward products](/course/part-3/theory/10-tensor-differentiation)

Putting Metal in that same training path would require a contract for where saved tensors and gradients live, a backward implementation in `f32`, and a numerical evaluation of the new training path. The Part VII Metal tests exercise forward execution.

## 5. Scope a kernel selection {#kernel-scope}

A function pointer is a callable value with a fixed signature. Here each eligible function accepts two borrowed CPU tensors and returns a tensor or its computation error. The scope takes a `FnOnce` callback because the caller's training invocation runs once and may consume a captured value. `thread_local!` gives each calling thread its own selected pointer. `Cell` allows the pointer to be copied out or replaced through a shared reference. The closure holds no outstanding borrow when the products run.

A guard is a local value with a destructor that restores the previous pointer when the value leaves its scope. Rust's `Drop` runs on ordinary exit and on panic unwinding. This restores the outer kernel during nested calls. A process abort ends the program. Keeping a pointer on each matmul operation means its backward pass uses the forward choice even after the caller's temporary selection has ended. A captured context would need additional ownership rules. Passing new arguments through every layer call would enlarge the earlier API for a single selected operation. [Rust thread-local storage](https://doc.rust-lang.org/std/macro.thread_local.html) · [Rust Drop](https://doc.rust-lang.org/std/ops/trait.Drop.html)

## Key ideas {#key-ideas}

- An execution engine decides the sequence of operations and when values enter or leave a backend; a backend implements the operations on its own values; a kernel performs the arithmetic.
- The Part VII forward plan accepts and returns host tensors. On Metal a chain can keep a resident `f32` value between operations until the final readback, and non-finite inputs are rejected before submission.
- A trait with an associated value type ties each backend to its value type in the signature: `Tensor` for the CPU, a resident handle for Metal.
- Separate shape errors from device errors so the caller can tell an invalid mathematical call from an execution environment that could not carry it out.
- In training, only the three CPU matmul products ($AB$, $GB^\mathsf{T}$ and $A^\mathsf{T}G$) take the selected kernel. Everything else stays on the existing CPU `f64` path, and the Metal tests exercise forward execution only.
- A scoped selection stores a function pointer in a `thread_local!` `Cell`, and a guard restores the previous pointer on drop. Each matmul node keeps its pointer so backward uses the forward choice.

## Common misconceptions

- An execution engine and an arithmetic kernel are the same layer.
- A forward backend interface establishes a device-placement policy for gradients.
- Restoring a scope's default should change the kernel used by nodes already built inside that scope.

## Knowledge check

**Conceptual.** Where are Metal intermediates held while a chain runs?

**Mathematical.** For $A$ shaped $2\times3$ and $B$ shaped $3\times4$, give the shapes of $G$ and both input gradients.

**Programming.** Why save the pointer on the node after using the scoped pointer for forward?

**Investigation.** Locate one arithmetic contribution in the [Computational Graph Inspector](/visual-lab/computational-graph-inspector) and identify who would do its numerical work in an engine.

::: details Answers

Intermediates can be held in device-associated values between calls. The shapes are $2\times4$ for $G$, then $2\times3$ and $3\times4$ for the two gradients. The saved pointer ties the rule to the node even if the scope has ended or another nested selection is active. In the inspector, an example is a multiplication contribution in a backward step. A kernel computes the contribution and the executor organizes which node receives it.
:::

## Completion criteria

- [ ] I can describe the forward contract and its errors.
- [ ] I can match the three CPU products to the forward value and the two gradients.
- [ ] I can explain how the scoped pointer is restored.

## Next

[Dynamic vs Static Computational Graphs](./02-dynamic-vs-static-computational-graphs) continues the course.

New terms from this lesson: [Execution engine](/glossary/d-f#execution-engine), [Associated type](/glossary/a-c#associated-type), [Scoped kernel selection](/glossary/s-z#scoped-kernel-selection).
