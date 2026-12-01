## 0005: Visual Laboratory instruments read validated graph snapshots

- **Status:** Accepted
- **Date:** 2026-11-30

### Context

PRD §5.5 and §6.7 ask for predefined examples first and engine exports later, with the viewer separate from the engine.

### Decision

The graph instruments read version 1 JSON, from `docs/public/snapshots/` or a file the learner opens locally. The viewer checks the structure and compares the recorded values and replayed gradients within its numerical tolerance.

Parser limits: operation `pow` takes two inputs; `stage: "backward"` needs a number in every `grad`; nodes must be topologically ordered.

### Alternatives considered

| Alternative | Why not |
| --- | --- |
| Compile the Rust engine to WebAssembly | Couples the site to an engine the repository does not contain |
| Compute gradients in the viewer | Would hide engine bugs instead of showing what the engine did |

### Consequences

A faulty export is refused with the list of problems, so the viewer also works as a debugging aid.
