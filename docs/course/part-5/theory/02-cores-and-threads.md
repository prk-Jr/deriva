---
track: theory
lesson: Part V · Theory lesson 2
status: available
prerequisites:
  - text: How a CPU Works
    link: /course/part-5/theory/01-how-a-cpu-works
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/02-parallel-tensor-operations
---

# Cores and Threads

<LessonMeta />

Two people can work on separate rows of a spreadsheet. Giving one person two task lists does not create a second person. Likewise, a software thread and a processor core are different things. A numerical program must decide both what can run independently and how to give that work to execution resources.

## Learning objectives

- Distinguish physical execution resources from software threads.
- Explain thread-safe ownership and borrowing.
- Trace the lifetime and panic behavior of a scoped worker.

## 1. Cores execute; threads describe execution {#cores}

A **core** is a processor execution resource capable of running an instruction stream. An operating-system **thread** is a schedulable sequence of execution with its own stack and registers as part of its saved state. Threads in a process share its address space. Scheduling assigns runnable threads to available resources; a thread can be paused and resumed elsewhere.

Some cores support simultaneous multithreading, exposing multiple hardware contexts that share execution resources. Other machines do not. Heterogeneous processors may have different kinds of core. Therefore an operating system's reported parallelism is a useful configuration hint, not a statement that every worker has equal speed or its own independent arithmetic unit. We do not infer physical core counts or cache layouts from a Rayon pool size.

Let $W$ denote independent work and $P$ the worker count. Ideal balanced compute time would be $W/P$ in units where one worker does one work unit per time unit. Real execution adds scheduling, communication and imbalance. For 12 equal jobs and 3 workers, 4 jobs each is the ideal assignment; 4 software threads do not promise a fourth active core.

## 2. Sharing a tensor safely {#thread-safety}

`Send` means a value's ownership can safely cross a thread boundary. `Sync` means a shared reference to a value can safely cross that boundary: equivalently, `T: Sync` when `&T: Send`. These are safety properties, not promises of simultaneous execution or deterministic answers. The compiler derives these auto traits from a type's contents unless an explicit rule says otherwise. [Rust's `Sync` documentation](https://doc.rust-lang.org/std/marker/trait.Sync.html) gives the precise reference relationship.

Part III's immutable tensor storage uses `Arc<[f64]>`. **Arc** means atomically reference counted: clones share an allocation and update its ownership count using atomic operations. `Rc` uses non-atomic counts and is for single-threaded sharing. `Arc` pays synchronization cost on ownership-count changes; reading every tensor element does not require incrementing that count. Wrapping a non-thread-safe mutable value in `Arc` does not make that value safe to share. Its `Send`/`Sync` implementations still depend on the contents. [Rust's Arc thread-safety section](https://doc.rust-lang.org/std/sync/struct.Arc.html#thread-safety) states this boundary.

The `Rc<RefCell<...>>` autograd graph remains single-threaded. We share plain immutable tensors or borrowed slices, not the graph's mutable gradient state. Replacing every `Rc` spelling with `Arc` would not design a thread-safe backward pass.

## 3. Scoped workers borrow their inputs {#scoped-threads}

Ordinary `thread::spawn` may outlive the function that started it, so borrowed local buffers are unsuitable unless their lifetime is sufficient. `thread::scope` instead bounds worker lifetimes. `scope.spawn` starts a scoped worker; the scope joins automatically before returning. A **join** waits for a worker to finish and establishes visibility of its completed work. Manually joining also lets the caller inspect a panic result. An unhandled worker panic makes the scope panic. [The standard-library scope contract](https://doc.rust-lang.org/std/thread/fn.scope.html) documents both borrowing and panic behavior.

Two scoped workers square the two halves of an array. Each receives its own half of the output, so neither needs a lock. Each snippet on this page is a complete program; save it as `examples/try_it.rs` in any package and run `cargo run --example try_it`. In the course workspace, Cargo also warns `missing documentation for the crate`, because the workspace enables the `missing_docs` lint; a first line such as `//! Trying out a primitive.` silences it.

```rust
use std::thread;

fn main() {
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut output = [0.0; 4];
    let (left_in, right_in) = input.split_at(2);
    let (left_out, right_out) = output.split_at_mut(2);
    thread::scope(|scope| {
        for (out, inp) in [(left_out, left_in), (right_out, right_in)] {
            // `move` moves the two slice references, not the elements.
            scope.spawn(move || {
                for (o, &x) in out.iter_mut().zip(inp) {
                    *o = x * x;
                }
            });
        }
    }); // the scope joins both workers before it returns
    println!("{output:?}");
}
```

It prints `[1.0, 4.0, 9.0, 16.0]`. Remove `move` and the compiler rejects the program (error E0373): the closure would borrow the loop variable `inp`, which goes out of scope at the end of each iteration, before the workers finish. It names only `inp`: through `out` the closure reaches the output elements themselves, while `inp` is passed by value to `zip`, so the closure needs the variable.

The map implementation creates the output vector outside the scope, partitions its mutable slice, and moves each distinct slice reference into one worker. `move` transfers the captured reference into the closure; it does not copy all the referenced elements or require moving the whole vector. Each worker also receives a shared input slice and a shared reference to `f`. Consequently `F: Fn(f64) -> f64 + Sync` is appropriate: the closure may be called through shared references from multiple workers. `FnMut` would require exclusive access to one callable, conflicting with that design. An atomic counter inside an `Fn + Sync` closure is possible, so reproducible numeric results additionally require a pure deterministic mapping.

`NonZero<usize>` expresses a positive worker request in the type. `NonZero::new(0)` returns `None`; `Some(value)` contains a valid request, and `.get()` extracts its integer. This avoids division by zero during partitioning. It does not guarantee thread creation will succeed. The implementation starts scoped threads per call to teach lifetimes; [Rayon's reusable pool](./10-rayon#pools) later avoids repeated start-up for many calls.

## 4. Follow assignments without assuming timing {#inspect}

In the [inspector](/visual-lab/cpu-gpu-execution-inspector), increase CPU workers from one to four for twelve elements. Count three elements per worker. Real threads need not advance together or finish in worker-number order. Keeping ownership separate from timing makes the reasoning valid even when the scheduler changes its choices.

## Key ideas {#key-ideas}

- A core is an execution resource; a thread is a schedulable sequence of execution that the operating system assigns to available resources. Reported parallelism is a configuration hint, not a count of equal, independent cores.
- Ideal balanced compute time is $W/P$; real execution adds scheduling, communication and imbalance.
- `Send` lets ownership cross a thread boundary and `Sync` lets a shared reference cross it. They are safety properties, not promises of simultaneous execution or deterministic answers.
- `Arc` shares an allocation with atomic ownership counts. Immutable tensors and borrowed slices can be shared; the single-threaded `Rc<RefCell<...>>` autograd graph is not.
- `thread::scope` bounds worker lifetimes so workers can borrow local buffers, and it joins them before returning. Giving each worker its own output slice avoids locks.
- Reason about ownership separately from timing: real threads need not advance together or finish in worker-number order.

## Common misconceptions

- A software thread is a physical core. Threads are scheduled onto execution resources.
- Arc makes all inner mutation safe. It synchronizes ownership counts, not arbitrary state.
- move copies the tensor into every thread. Moving a reference transfers that reference.

## Knowledge check

**Conceptual.** Why can an immutable tensor cross a thread boundary while its autograd graph cannot automatically do so?

**Mathematical.** Divide 15 equal jobs among 3 workers ideally.

**Programming.** What do `Sync` and `thread::scope` each guarantee?

**Investigation.** Request more scoped workers than elements. Predict whether every request must receive an element.

::: details Answers

Tensor storage uses shareable immutable data; the graph uses single-threaded interior-mutability mechanisms. Ideally 5 jobs each. `Sync` permits safe shared references; scope bounds borrowed worker lifetimes and joins. There cannot be more nonempty disjoint chunks than elements; excess requested workers need no work. None of these facts proves speedup.
:::

## Completion criteria

- [ ] I can distinguish physical execution resources from software threads.
- [ ] I can explain thread-safe ownership and borrowing.
- [ ] I can trace the lifetime and panic behavior of a scoped worker.

## Next

[Cache Hierarchy](/course/part-5/theory/03-cache-hierarchy) continues the theory. [The implementation companion](/course/part-5/implementation/02-parallel-tensor-operations) makes these contracts executable.

New terms from this lesson: [core](/glossary/a-c#core), [thread](/glossary/s-z#thread), [send](/glossary/s-z#send), [sync](/glossary/s-z#sync), [scoped thread](/glossary/s-z#scoped-thread), [join](/glossary/g-m#join), [simultaneous multithreading](/glossary/s-z#simultaneous-multithreading).
