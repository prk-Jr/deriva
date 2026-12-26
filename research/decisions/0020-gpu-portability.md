## 0020: Portable backend selection for the Part VI GPU code

- **Status:** Accepted (amends 0012)
- **Date:** 2026-12-26
- **Release:** Part VI

### Context

Decision 0012 used wgpu with the native Metal backend only and rejected "enable and claim other wgpu backends now" because other backends needed compatible hardware, drivers and dedicated numerical and execution verification. As a result `Gpu::new()` returned `UnsupportedPlatform` on every non-macOS system, and the opt-in hardware tests could only run on a Mac. No hardware test ran in CI at all (hosted macOS runners are assumed, not checked, to lack the recorded Apple M3 adapter).

Mesa's lavapipe (a conformant Vulkan 1.3 implementation that runs on the CPU) is installable on GitHub's Ubuntu runners, which gives a way to execute the GPU code path, through a real Vulkan driver, in CI.

### Decision

- Compile wgpu 30.0.2 with the `metal`, `vulkan` and `dx12` features (plus `std`, `wgsl`, no defaults). wgpu builds each only for the platforms that have the API, so a macOS build still contains only Metal.
- Select the instance's backends per target operating system in one constant in `device.rs`: `METAL` on macOS, `VULKAN` on Linux, `VULKAN | DX12` on Windows, none elsewhere (`UnsupportedPlatform`, as before). No environment override.
- Request the adapter with `PowerPreference::HighPerformance`, so hardware GPUs rank before CPU implementations such as lavapipe on machines that have both (the default `None` keeps enumeration order).
- Keep every host-side rule unchanged: `f32` only, the element cap, the upload and operand magnitude caps, NaN and infinity rejection on upload, device ownership, default limits, no optional features.
- The device test asserts the backend expected for the operating system, written independently of `device.rs`. Other test files keep their `metal_` names for continuity; their `#[ignore]` reasons become backend-neutral.
- Add a non-required GitHub Actions workflow (`.github/workflows/gpu.yml`) that installs Mesa's Vulkan drivers on `ubuntu-24.04`, restricts the Vulkan loader to lavapipe, and runs `cargo test -p deriva-gpu -p deriva-engine -- --ignored --nocapture`.
- Recorded GPU outputs stay in plain `text` blocks labelled with the Apple M3 / Metal stack, not `Output of (macOS):` blocks, because the verifier runs those commands on the GPU-less Linux lessons job and compares them on hosted macOS runners whose adapter is not an Apple M3.

### What counts as verified, per backend

| Backend | Status |
| --- | --- |
| Metal | Every recorded result; all opt-in tests pass on Apple M3 (macOS, Rust 1.99.1). |
| Vulkan on lavapipe | Verified once the `gpu.yml` job has passed on GitHub. Checks backend selection and kernel correctness, not performance or the numerics of a physical GPU. |
| Vulkan on hardware | Type-checked from macOS for x86_64-unknown-linux-musl (clippy, no link); not run by the course. |
| DX12 | Enabled in the manifest (Windows dependency tree inspected with `cargo tree`); never built or run by the course. |

### Alternatives

| Alternative | Tradeoff |
| --- | --- |
| Keep Metal only (0012) | No GPU test can run in CI; Linux and Windows learners cannot run Part VI's GPU path. |
| `Backends::PRIMARY` or wgpu defaults | Implicit per-platform choice; defaults also compile OpenGL ES, whose downlevel limits are untested. |
| `WGPU_BACKEND` / `WGPU_ADAPTER_NAME` overrides | A second configuration path to document and test. |
| Vulkan on macOS through MoltenVK | Extra translation layer and feature (`vulkan-portability`) with no benefit over native Metal. |
| Default `PowerPreference::None` | On a Linux machine with a GPU and lavapipe, the CPU driver could be selected silently. |
| A Mac CI runner for Metal | Assumed (not checked): hosted macOS runners are virtual machines without the recorded Apple M3 adapter, so recorded outputs would still not compare. |
| Rename `tests/metal_*.rs` | Clearer names, but stale old files would remain in existing learner workspaces and many cross-references would change. |

### Consequences

Linux and Windows learners can run the GPU lessons on their own hardware, with results that are theirs, not the course's. CI exercises backend selection and every hardware test on a CPU Vulkan driver. Shader results that WGSL leaves open (built-in accuracy within allowances, NaN under finite-math assumptions, subnormal flushing) and all timings stay backend- and driver-specific; the Metal probe observations remain Metal facts. DX12 and hardware Vulkan remain unverified until someone runs them.
