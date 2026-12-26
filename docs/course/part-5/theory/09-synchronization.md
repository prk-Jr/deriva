---
track: theory
lesson: Part V · Theory lesson 9
status: available
prerequisites:
  - text: Work Partitioning
    link: /course/part-5/theory/08-work-partitioning
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/03-parallel-reductions
---

# Synchronization

<LessonMeta />

Four workers adding into one total need more than permission to read memory. They must agree on how updates become one coherent result. Synchronization makes such relationships explicit, often at a cost. The first question is whether we can remove shared mutation entirely.

## Learning objectives

- Distinguish data races from logical races.
- Explain mutex guards, poisoning and atomic ordering.
- Prefer private partials over a contended shared total.

## 1. Two meanings of race {#races}

A **data race** involves unsynchronized conflicting accesses, at least one a write, to the same memory location across threads. Safe Rust's ownership and synchronization rules prevent such races. A **logical race** is a schedule-dependent mistake in the program's intended protocol; race-free primitives do not automatically prevent it.

Imagine a shared total initially 0. Two workers both read 0, compute 0+1, then store 1. The desired total is 2 but the last store leaves 1. A lock around the entire read-modify-write prevents the lost update. Locking the read and write separately can remain logically wrong even though each protected access is individually safe.

## 2. A mutex grants exclusive access {#mutex}

`Mutex<T>` is a mutual-exclusion wrapper. `lock()` returns a `LockResult<MutexGuard<T>>`. The guard provides access to the protected value, and dropping the guard releases the lock. In `let mut total = mutex.lock().unwrap(); *total += x;`, the local binding is a guard, not an owned copy of the floating-point number. Keep its lifetime as short as the protected operation requires.

The guard's lifetime is the lock's lifetime. Each worker below sums its part first and locks only to add one partial, so the lock is held for one addition. Each snippet on this page is a complete program; save it as `examples/try_it.rs` in any package and run `cargo run --example try_it`. In the course workspace, Cargo also warns `missing documentation for the crate`, because the workspace enables the `missing_docs` lint; a first line such as `//! Trying out a primitive.` silences it.

```rust
use std::sync::Mutex;
use std::thread;

fn main() {
    let total = Mutex::new(0.0_f64);
    thread::scope(|scope| {
        for part in [[1.0, 2.0], [3.0, 4.0]] {
            let total = &total;
            scope.spawn(move || {
                let partial: f64 = part.iter().sum(); // computed without the lock
                let mut guard = total.lock().unwrap(); // the lock is held from here
                *guard += partial;
            }); // until `guard` is dropped at the end of the closure
        }
    });
    println!("{}", total.into_inner().unwrap());
}
```

It prints `10`. Locking before the `sum` would hold the lock for the whole loop and serialize the workers.

A panic while holding the lock normally marks it **poisoned**; subsequent locks return an error so callers can decide whether protected invariants need repair. `unwrap()` deliberately propagates that error as a panic in our demonstration rather than claiming recovery. Rust documents poisoning as an advisory mechanism, not a substitute for safety guarantees. [Mutex documentation](https://doc.rust-lang.org/std/sync/struct.Mutex.html) explains guard ownership and poison handling.

`Arc<Mutex<f64>>` allows owned sharing of a protected total across ordinary spawned threads. Scoped workers may borrow a `Mutex<f64>` without Arc when its lifetime already covers them. The simpler alternative, disjoint outputs or private partial sums, avoids contended shared mutation. `RefCell` checks borrows only within its single-threaded use model; it is not a replacement for a mutex across threads.

A lock per added element serializes updates and can cause waiting and cache-line movement. It also makes sum order depend on which worker acquires the lock first. Race-free addition is not a reproducible floating-point reduction.

## 3. Atomics protect individual operations {#atomics}

An **atomic operation** appears indivisible with respect to the relevant concurrent accesses. Rust provides atomic integer and boolean types on supporting targets. `AtomicUsize::fetch_add(1, ordering)` can count events without a mutex. It does not provide a portable `f64` `fetch_add` counterpart in this milestone; converting a float to integer bits and adding those bits is not floating-point addition.

An atomic's **memory ordering** controls its relationship to other memory accesses. `Relaxed` preserves atomicity of that operation without publishing unrelated writes. `Release` and a corresponding `Acquire` can establish visibility of preceding writes when the acquire observes the publication; `AcqRel` combines roles for read-modify-write. `SeqCst` additionally constrains participating operations with a single sequentially consistent ordering. These choices are semantic requirements, not a ranking of numerical accuracy. [Rust's Ordering variants](https://doc.rust-lang.org/std/sync/atomic/enum.Ordering.html) define their guarantees.

Four workers count 1,000 events each with relaxed increments:

```rust
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

fn main() {
    let calls = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..1000 {
                    calls.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    }); // joining the workers makes every increment visible here
    println!("{}", calls.load(Ordering::Relaxed));
}
```

It prints `4000`. Every run gives 4000, because each `fetch_add` is indivisible; a plain `usize` behind `&mut` would not even compile here.

For an event counter whose final value is inspected after all workers join, relaxed increments can suffice: the counter is not being used to publish a separate data buffer, and joining provides the completion boundary. Changing an output-ready flag to relaxed because it seems faster can break a publication protocol. Use library synchronization rather than inventing one here. An `Arc`'s internal atomic reference count likewise does not make arbitrary updates to its contents synchronized.

## 4. Private partials make sharing unnecessary {#partials}

For $N$ values and $P$ nonempty chunks, compute $P$ private sums, then combine them. The total additions remain proportional to $N$; synchronization is at task completion rather than at every element. Four chunks of two values each produce four partials and a combine stage instead of eight visits to one shared total. The exact reduction tree remains a separate numerical decision.

A **barrier** makes all participants wait at a shared phase boundary. A **deadlock** occurs when progress waits in a cycle, such as each worker holding one lock while waiting for another. Joining workers while holding a lock they need is another pattern to avoid. Our private-partial design needs no per-element locks or hand-written barriers.

## 5. Reveal the necessary wait {#inspect}

In CPU reduction mode in the [inspector](/visual-lab/cpu-gpu-execution-inspector), retain private partials as the final combination appears. Explain why the combine cannot read unfinished partials. Compare this dependency with the fixed private-partial implementation in [parallel reductions](../implementation/03-parallel-reductions). A sequential animation does not demonstrate actual lock contention or ordering on hardware.

## Key ideas {#key-ideas}

- A data race is unsynchronized conflicting access to the same memory location, which safe Rust prevents. A logical race is a schedule-dependent protocol mistake, such as a lost update, which race-free primitives do not prevent automatically.
- `Mutex<T>` gives exclusive access through a guard; dropping the guard releases the lock. Keep the guard's lifetime as short as the protected operation requires.
- A panic while holding the lock normally poisons it: later locks return an error, so callers can decide whether protected invariants need repair.
- Atomic operations are indivisible. Memory ordering (`Relaxed`, `Acquire`/`Release`, `AcqRel`, `SeqCst`) controls their relationship to other memory accesses, not numerical accuracy.
- A locked shared total is race-free but its addition order depends on lock acquisition. Private partials combined at task completion avoid contended shared mutation and keep the reduction tree a separate, explicit choice.

## Common misconceptions

- A mutex makes addition deterministic. It serializes access but does not fix acquisition order.
- Relaxed means not atomic. Atomicity remains; unrelated memory ordering does not.
- Atomic integer addition can add floating-point bit patterns. That computes unrelated integer arithmetic.

## Knowledge check

**Conceptual.** Why prefer private partials to a locked total?

**Mathematical.** Show how two read-add-write operations can lose an increment.

**Programming.** What releases a `MutexGuard`, and what does poisoning report?

**Investigation.** Can a correct locked sum differ from a fixed-tree sum?

::: details Answers

Private partials reduce contention and make arithmetic order explicit. Both read 0 and store 1, losing one increment. Dropping the guard unlocks; poisoning flags a panic that may have interrupted an invariant. Yes: different lock acquisition orders round differently, so correctness needs a declared numerical contract.
:::

## Completion criteria

- [ ] I can distinguish data races from logical races.
- [ ] I can explain mutex guards, poisoning and atomic ordering.
- [ ] I can prefer private partials over a contended shared total.

## Next

[Rayon](/course/part-5/theory/10-rayon) continues the theory. [The implementation companion](/course/part-5/implementation/03-parallel-reductions) makes these contracts executable.

New terms from this lesson: [synchronization](/glossary/s-z#synchronization), [data race](/glossary/d-f#data-race), [logical race](/glossary/g-m#logical-race), [mutex](/glossary/g-m#mutex), [mutex guard](/glossary/g-m#mutex-guard), [poisoning](/glossary/n-r#poisoning), [atomic operation](/glossary/a-c#atomic-operation), [memory ordering](/glossary/g-m#memory-ordering), [barrier](/glossary/a-c#barrier), [deadlock](/glossary/d-f#deadlock).
