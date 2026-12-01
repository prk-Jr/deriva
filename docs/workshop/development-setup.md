# Development Setup

Everything you need installed, and the commands you will use daily.

## Tools

| Tool | Version | Used for | Install |
| --- | --- | --- | --- |
| Rust (via `rustup`) | Current stable. The learner workspace declares Rust 1.85 for the early crates and 1.87 for the GPU and engine crates. | Building the engine | [rustup.rs](https://rustup.rs/) |
| `rustfmt`, `clippy` | Ship with Rust | Formatting and linting | `rustup component add rustfmt clippy` (the lesson's `rust-toolchain.toml` does this automatically) |
| Node.js | 22.18 or newer | The course website | [nodejs.org](https://nodejs.org/) |
| npm | Ships with Node.js | Website dependencies | — |

Check them:

```bash
cargo --version
node --version
```

The course was verified with Rust 1.99.1 and Node.js 24.12.0 on macOS (Apple Silicon).

## Running the course website

From the repository root:

```bash
cargo run-docs      # installs docs dependencies if needed, then serves http://localhost:5173
cargo build-docs    # builds the static site into docs/.vitepress/dist
```

Both are Cargo aliases defined in `.cargo/config.toml`. Cargo aliases can only expand to other Cargo arguments, so they run a small helper program in `xtask/`, which calls npm. Without Cargo:

```bash
cd docs
npm install
npm run dev
```

## Daily commands for the engine

Once you have built the workspace from [implementation lesson 1](/course/implementation/01-numerical-derivatives):

```bash
cargo test --workspace                      # unit, integration and doc tests
cargo run --example numerical_derivative    # run an example
scripts/check.sh                            # every check: build, test, fmt, clippy, example
cargo doc --open                            # browse your crate's documentation
```

## Editor

Any editor with **rust-analyzer** works well: it shows types, errors and documentation as you type. Run `cargo fmt` before committing; `scripts/check.sh` fails on unformatted code.

## Known issue: dev-server advisories

The course lockfile resolves VitePress 1.6.4 through Vite 5.4.21 to esbuild 0.21.5. The [upstream advisory](https://github.com/evanw/esbuild/security/advisories/GHSA-67mh-4wv8-2f99) covers esbuild’s own development server, including when it binds to loopback. GitHub Pages serves the static build. See [decision 0003](/architecture/decisions#_0003-documentation-and-visualization-stack).
