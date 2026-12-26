#!/usr/bin/env python3
"""Merge a part's glossary additions into the glossary section pages.

Usage: python3 authoring/tools/merge_glossary.py authoring/work/additions/part-4/glossary.md

The glossary is split into docs/glossary/{a-c,d-f,g-m,n-r,s-z}.md. Entries
are `### Term` blocks. A term that already exists (case-insensitive) is
skipped and reported: a repeated heading would change the anchor
(`#term-1`), breaking links. Afterwards every entry is re-sorted into the
page for its first letter; each page keeps its header (frontmatter, title
and section links). Link to a term as /glossary/<section>#<anchor>, and
update docs/glossary/index.md's term counts.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SECTIONS = [('a-c', 'abc'), ('d-f', 'def'), ('g-m', 'ghijklm'), ('n-r', 'nopqr'), ('s-z', 'stuvwxyz')]


def entries(text):
    out = {}
    for block in re.split(r'(?m)^(?=### )', text):
        if block.startswith('### '):
            # An entry ends at the next level-2 heading too, so hand-off section
            # headings (`## g-m`) and notes after the last entry are not copied.
            block = re.split(r'(?m)^## ', block, maxsplit=1)[0]
            name = block.split('\n', 1)[0][4:].strip()
            out[name] = block.strip()
    return out


def sort_key(name):
    return re.sub(r'^[^A-Za-z0-9]+', '', name).lower()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pages = {name: (REPO / 'docs' / 'glossary' / f'{name}.md') for name, _ in SECTIONS}
    heads, existing = {}, {}
    for name, path in pages.items():
        text = path.read_text()
        heads[name] = text[: text.index('\n### ')].rstrip() + '\n'
        existing.update(entries(text))
    new = entries(Path(sys.argv[1]).read_text())
    known = {k.lower() for k in existing}
    skipped = sorted(k for k in new if k.lower() in known)
    for name, block in new.items():
        if name.lower() not in known:
            existing[name] = block
    placed = 0
    for name, letters in SECTIONS:
        names = sorted((k for k in existing if sort_key(k)[:1] in letters), key=sort_key)
        placed += len(names)
        pages[name].write_text(heads[name] + ''.join('\n' + existing[k] + '\n' for k in names))
        print(f'{name}: {len(names)} entries')
    if placed != len(existing):
        sys.exit('An entry starts with a character outside A–Z; add it to a page by hand.')
    print(f'{len(existing)} entries; skipped existing: {skipped}. Update the counts in docs/glossary/index.md.')


if __name__ == '__main__':
    main()
