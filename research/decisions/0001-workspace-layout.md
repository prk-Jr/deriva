## 0001: Workspace layout and initial crate set

- **Status:** Accepted
- **Date:** 2026-11-28
- **Release:** 0.1

### Context

The PRD proposes six crates (`deriva-core`, `deriva-autograd`, `deriva-tensor`, `deriva-cpu`, `deriva-gpu`, `deriva-nn`) and asks to "start with the smallest working crate set" and to "create empty future crates only if they serve a real workspace or dependency-management purpose". Release 0.1 implements numerical differentiation only.

The repository started as a single-package `cargo new --lib` scaffold, with a placeholder `add` function, edition 2024 and no dependencies.

The Rust engine is written by the learner from the implementation lessons, so this record describes the layout **the course teaches**. The learner builds it in a separate project outside the course repository ([Numerical Derivatives, Step 0](/course/implementation/01-numerical-derivatives#create-learner-project)); the original scaffold stays in the repository unused.

### Decision

- The root `Cargo.toml` becomes a **virtual workspace** manifest: it defines the workspace and shared settings but is not a package itself.
- Create **one** library crate, `crates/deriva-core`. Numerical differentiation goes in `deriva-core::differentiation`, matching the PRD's description of that crate as "foundational mathematical and numerical utilities".
- Do **not** create the other five crates yet. They would contain no code and would suggest functionality that does not exist.
- Runnable examples live in numbered folders under `examples/`. A virtual workspace root cannot own examples, so a small unpublished package, `examples/Cargo.toml` (`deriva-examples`), registers each one. This keeps the PRD's command `cargo run --example numerical_derivative` working from the repository root.
- Integration tests live in `crates/deriva-core/tests/`, next to the crate they test. The PRD's top-level `tests/` directory is kept for future cross-crate tests and is not created empty.
- Step 1 of the implementation lesson tells the learner to remove the placeholder `src/lib.rs`.
- Shared settings (`edition = "2024"`, `rust-version = "1.85"`, lints) live in `[workspace.package]` and `[workspace.lints]`. The edition is kept from the original scaffold.

### Alternatives considered

| Alternative | Why not |
| --- | --- |
| Keep a root `deriva` package and add crates beside it | Root package and member crates mixed together; the root crate has no clear responsibility |
| Create all six crates now as empty shells | Contradicts the PRD's instruction; empty crates misrepresent progress |
| Put examples in `crates/deriva-core/examples/` | Works, but loses the PRD's course-ordered `examples/01-foundations/` layout |
| A `[[example]]` entry in `deriva-core` pointing at `../../examples/...` | Ties the course structure to one crate; the second crate's examples would need a different home |

### Consequences

- Later lessons use a `crates/*` member glob, so creating a package directly under `crates/` adds it to the learner workspace.
- From the learner workspace root, `cargo run --example <name>` searches the selected packages. The lessons register their examples in workspace packages selected by default.
- The `deriva-examples` package has an empty library target (`examples/lib.rs`), because Cargo requires a package to have at least one target of its own.
