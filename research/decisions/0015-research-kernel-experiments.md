## 0015: Keep kernel experiments separate from default execution

- **Status:** Accepted
- **Release:** Part VIII
- **Date:** 2026-12-01

### Context

Part VIII teaches how to challenge an execution policy with a reproducible experiment. Earlier conclusions apply to their observed fixtures and hardware. Decision 0014 defines the correctness reference, the checked Metal boundary and CPU-only training.

### Decision

Use the Part III CPU tensor product as the correctness reference. The CPU experiment observes Part V's existing size-based selector, checks both candidates and compares their recorded medians. Keep its measured choice in the example. Trace the actual CPU method rather than duplicating the threshold in the experiment.

Extend the existing Part VI Metal element-wise dispatcher with one same-shape fused add and ReLU operation. Use the existing host checks, magnitude policy, ownership and buffer conventions. Compare the fused and staged Metal outputs separately with the CPU reference within a stated finite `f32` tolerance. Hardware tests are opt-in. Keep the Part VII forward interface and CPU training unchanged. Record dispatch structure and numerical observations without using them to claim a speedup.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| Replace the default CPU policy with one timed choice | A measured ranking reflects these shapes, candidates, system state and worker count. Promotion would need an independent validation set and a calibration cost model. |
| Build a general GPU fusion planner | Adds scheduling and intermediate-value contracts beyond the one explicit kernel that the experiment needs. |
| Route the custom kernel into training | Extends saved-value placement and backward precision beyond decision 0014. |

### Consequences

Both lessons produce reproducible examples and publish their observed results with validity threats. The course adds no registry dependencies. The advanced theory pages leave engine extensions as research topics.
