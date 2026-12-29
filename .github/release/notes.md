The `deriva` command-line program, built from the [Deriva course](https://prk-jr.github.io/deriva/). It trains, saves and uses the course's three model types: an MLP on tabular CSV data, a CNN on images, and a character-level transformer on text. Every line of it is written and explained in the course.

## Download

| Platform | Archive |
| --- | --- |
| macOS, Apple Silicon | `deriva-VERSION-aarch64-apple-darwin.tar.gz` |
| macOS, Intel | `deriva-VERSION-x86_64-apple-darwin.tar.gz` |
| Linux, x86-64 (glibc 2.35+) | `deriva-VERSION-x86_64-unknown-linux-gnu.tar.gz` |
| Linux, ARM64 (glibc 2.35+) | `deriva-VERSION-aarch64-unknown-linux-gnu.tar.gz` |
| Windows, x86-64 | `deriva-VERSION-x86_64-pc-windows-msvc.zip` |

Each archive holds the program, `iris.csv` to try it on, a README with the commands, and the licences, including those of every crate compiled in. Check a download against `SHA256SUMS` with `shasum -a 256 -c SHA256SUMS --ignore-missing` (macOS) or `sha256sum -c SHA256SUMS --ignore-missing` (Linux).

```sh
tar -xzf deriva-VERSION-aarch64-apple-darwin.tar.gz
cd deriva-VERSION-aarch64-apple-darwin
./deriva train-tabular iris.csv --out iris.model
./deriva predict-tabular iris.model iris.csv
```

The macOS binaries are not notarized. If macOS refuses to open the program, run `xattr -d com.apple.quarantine ./deriva` once.

To build from source instead: clone the repository and run `cargo build --release -p deriva-cli` in `deriva/` (Rust 1.87 or later).
