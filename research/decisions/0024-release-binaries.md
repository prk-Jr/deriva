## 0024: Release the `deriva` program as GitHub release binaries, not crates.io packages

- **Status:** Accepted
- **Release:** after Part XI
- **Date:** 2026-12-29

### Context

Part XI produced a usable program, `deriva`, but the only way to get it was to clone the repository and build it with Cargo. People who want to try the models without installing Rust had no way in, and nothing marked a version of the course and product that a learner could return to. The owner asked for releases. Two channels were considered: GitHub releases with prebuilt binaries, and publishing the twelve crates to crates.io.

The package name `deriva` is already taken on crates.io by an unrelated project. `deriva/` is generated from the lessons, so any packaging metadata added there would also appear in every learner's own project.

### Decision

- **GitHub releases with binaries.** `.github/workflows/release.yml` runs on a `v*` tag. It builds `deriva-cli` in release mode on native runners for five targets:
  - macOS: `aarch64-apple-darwin` on `macos-15` and `x86_64-apple-darwin` on `macos-15-intel`.
  - Linux: `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` on Ubuntu 22.04, which sets a glibc floor of 2.35.
  - Windows: `x86_64-pc-windows-msvc` on `windows-2025`.
- **Each build job also:**
  - runs the `deriva-io`, `deriva` and `deriva-cli` tests on that platform (the Engine check covers only Linux);
  - packs the program with `iris.csv`, a README, the licences and a third-party notices file;
  - smoke-tests the packed folder by checking exit codes, model files, prediction counts and that a damaged file is refused.
- **The release job** runs only on tags and is the only job with write permission. It checks that the tag equals the version in `deriva/Cargo.toml`, writes `SHA256SUMS`, and creates a **draft** release. The owner inspects the assets and publishes it.
- **Pull requests** that change the release files run every job except the release job, so the workflow is proven before a tag exists.
- **Nothing in `deriva/` changes.** Binary stripping and thin LTO are set through `CARGO_PROFILE_RELEASE_*` variables in the workflow, and the packaging files live in `.github/release/`.
- **Third-party notices** come from `.github/release/third-party-licenses.py`, a standard-library Python script. It walks `cargo tree` for the binary's normal dependencies on every target and copies each crate's licence files from Cargo's source cache. Every dependency is under a permissive licence: MIT, Apache-2.0, Zlib, ISC, BSD-2-Clause, Unicode-3.0 or Unlicense. Ten crates ship no licence file. For those, the script lists their authors and appends the standard MIT and Apache-2.0 texts.
- **Not published to crates.io**, by the owner's choice. If that changes, the umbrella crate will be published as **`deriva-ml`**, keeping `deriva` as its library name so code still writes `deriva::`. The other eleven crate names were free on 2026-12-29. Publishing metadata (repository, readme, versions on path dependencies) would be added at publish time rather than in the lessons.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| Publish to crates.io as well | `cargo install` and library use without cloning. But it is permanent (versions can only be yanked), needs a crates.io token, and needs a new umbrella name. Deferred by the owner. |
| Cross-compile everything from one Linux runner (`cross`, `cargo-zigbuild`) | Fewer runners, but adds tools and Docker, and the binaries could not be run where they were built. Native runners let each archive be smoke-tested. |
| `cargo-dist` | Generates the whole pipeline, plus installers. Adds a tool and generated workflow code the course would have to explain, for features not needed yet. |
| `cargo-about` for notices | Full SPDX handling, but adds a tool to install and configure. The script is about 90 lines and fails visibly when a crate has no licence file. |
| Static musl Linux binaries | No glibc floor, but needs a cross toolchain for wgpu's dependencies. glibc 2.35 covers current distributions. |
| Publish the release directly (not a draft) | One step fewer. A draft lets the owner check the assets before anything is public. |

### Consequences

- A tag pushed by the owner produces a draft release with five archives and checksums. Publishing the draft is a manual step.
- The macOS binaries are not notarized. The README in each archive and the release notes explain how to remove the quarantine flag. Notarization would need an Apple Developer account.
- The Windows build is now tested, through those three crates, on every release-file change and every tag.
