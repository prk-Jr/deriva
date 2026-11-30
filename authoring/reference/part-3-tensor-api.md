# Part III report

**Pages** (19): `docs/course/part-3/theory/01`–`10`, `implementation/01`–`06`, `practice/{exercises,experiments,checkpoint}.md`. Theory `10-tensor-differentiation` is **extra**: PRD topic 12 has no manifest entry.

**Crate:** `deriva-tensor` (13 source files, 8 examples, 6 test files plus `tests/support`). No external dependencies; `deriva-core` is a dev-dependency.

**API**
- `Tensor` (immutable, `Arc<[f64]>`, `Send + Sync`, cheap clone): `from_vec scalar vector arange full zeros ones`; `shape strides offset rank len is_empty`; `get item iter to_vec as_slice is_contiguous to_contiguous shares_storage_with`; views `reshape permute transpose narrow select broadcast_to`; `map zip_with try_add try_sub try_mul try_div add_scalar mul_scalar exp ln tanh relu`; panicking `+ - * /`, unary `-` on `&Tensor`; `sum mean max`, `{sum,mean,max}_axis(axis, keep_dim)`; `sum_to_shape`; `matmul` (rank 2).
- `broadcast_shapes`, `TensorError`, `summation::*`, `shape::*`.
- `Var` (`Rc`, not `Send`): `new constant detach value grad shape is_leaf requires_grad zero_grad set_value backward`; `try_add try_sub try_mul try_div matmul negate add_scalar mul_scalar exp ln tanh relu sum mean sum_axis reshape transpose`. Gradients accumulate until `zero_grad`.

**Verification:** the brief's `npm run verify:code` command **passed** (7 lessons, every output block matched). Final crate: 43 unit, 43 integration, 2 doc tests. 21 mutations, all detected; a reviewer found one untested defect (relu gradient at NaN), now fixed and tested. Checkpoint solution and bugs were run. Parts I, II and III together (16 lessons, as on disk at the time) also passed.

**Not verified:** site build and rendering. Links, anchors, fences and explicit ids were checked with my own script, not VitePress; `/architecture/*` links were not. Bibliography, etymologies and history are from memory.

**Known gaps:** `ln` of a negative has value NaN but gradient `1/x`, as in Part II; no max gradient, batched matmul, negative strides or `f32`; very deep graphs overflow on drop; slow iterator; timings come from a loaded machine.

**Coordinator:**
1. Add theory 10 to `curriculum.ts`; switch on links.
2. Merge the glossary, de-duplicating against Part II: a repeated heading changes its anchor.
3. Re-run the cumulative verifier once Parts I and II are final.
4. Scratch copies remain in `authoring/p3work` and `authoring/target-part3*`; my cleanup was blocked by a safety check.
