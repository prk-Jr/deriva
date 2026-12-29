"""Collect the licence notices of every crate compiled into the `deriva` binary.

Run from `deriva/` after `cargo fetch --locked`:

    python3 -I ../.github/release/third-party-licenses.py > THIRD-PARTY-LICENSES.txt

The list comes from `cargo tree` over the normal (non-dev, non-build)
dependencies of `deriva-cli` for every target, so one file covers all the
release archives. Each crate's licence files are copied from Cargo's source
cache. A crate that ships none (several objc2 crates, profiling, spirv)
is listed with its SPDX expression and authors, and the standard Apache-2.0
and MIT texts are appended once at the end, read from this repository's
LICENSE-APACHE and LICENSE-MIT without their copyright lines.
"""

import json
import subprocess
import sys
from pathlib import Path

NOTICE_PREFIXES = ("license", "licence", "copying", "notice", "unlicense", "copyright")


def cargo(*args):
    return subprocess.run(["cargo", *args], check=True, capture_output=True, text=True).stdout


def shipped_crates():
    """(name, version) of every registry crate in the binary's dependency graph."""
    tree = cargo(
        "tree", "--locked", "-p", "deriva-cli", "-e", "normal",
        "--target", "all", "--prefix", "none", "--format", "{p}",
    )
    crates = set()
    for line in tree.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("v"):
            continue
        # Workspace crates print their path, for example "(/…/deriva-io)".
        if len(parts) > 2 and parts[2].startswith("(/"):
            continue
        crates.add((parts[0], parts[1][1:]))
    return crates


def notice_files(directory):
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.name.lower().startswith(NOTICE_PREFIXES)
    )


def main():
    metadata = json.loads(cargo("metadata", "--locked", "--format-version", "1"))
    packages = {(p["name"], p["version"]): p for p in metadata["packages"]}
    out = sys.stdout
    out.write(
        "Third-party software in the deriva binary\n"
        "==========================================\n\n"
        "The deriva program is licensed under MIT OR Apache-2.0 (see\n"
        "LICENSE-MIT and LICENSE-APACHE). It contains the following crates,\n"
        "each under its own licence, reproduced below.\n\n"
    )
    missing = []
    for key in sorted(shipped_crates()):
        package = packages[key]
        name, version = key
        out.write("=" * 72 + "\n")
        out.write(f"{name} {version}\n")
        out.write(f"License: {package.get('license') or 'unspecified'}\n")
        if package.get("repository"):
            out.write(f"Repository: {package['repository']}\n")
        files = notice_files(Path(package["manifest_path"]).parent)
        if not files:
            missing.append(name)
            authors = ", ".join(package.get("authors") or []) or "the crate's authors"
            out.write(f"Copyright: {authors}\n")
            out.write("(The package contains no licence file; the standard texts of\n"
                      "its licences are at the end of this file.)\n\n")
            continue
        for path in files:
            out.write(f"\n--- {path.name} ---\n\n")
            out.write(path.read_text(encoding="utf-8", errors="replace").rstrip() + "\n")
        out.write("\n")
    if missing:
        root = Path(__file__).resolve().parents[2]
        for title, filename in (("Apache License 2.0", "LICENSE-APACHE"), ("MIT License", "LICENSE-MIT")):
            text = (root / filename).read_text(encoding="utf-8")
            body = "\n".join(l for l in text.splitlines() if not l.startswith("Copyright (c)"))
            out.write("=" * 72 + f"\nStandard text: {title}\n\n{body.strip()}\n\n")
    print(f"{len(packages)} packages in metadata; notices written; "
          f"no licence file: {', '.join(missing) or 'none'}", file=sys.stderr)


if __name__ == "__main__":
    main()
