#!/usr/bin/env python3
"""Merge a part's glossary additions into docs/glossary/index.md.

Usage: python3 authoring/tools/merge_glossary.py authoring/work/additions/part-4/glossary.md

Entries are `### Term` blocks. A term that already exists (case-insensitive)
is skipped and reported: a repeated heading would change the anchor
(`#term-1`), breaking links. Afterwards every entry is re-sorted into the
A–C, D–F, G–M, N–R and S–Z sections.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GLOSSARY = REPO / 'docs' / 'glossary' / 'index.md'


def entries(text):
    out = {}
    for block in re.split(r'(?m)^(?=### )', text):
        if block.startswith('### '):
            name = block.split('\n', 1)[0][4:].strip()
            out[name] = re.split(r'\n## ', block)[0].strip()
    return out


def sort_key(name):
    return re.sub(r'^[^A-Za-z0-9]+', '', name).lower()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    text = GLOSSARY.read_text()
    head = text[: text.index('\n## A–C')]
    existing = entries(text)
    new = entries(Path(sys.argv[1]).read_text())
    known = {k.lower() for k in existing}
    skipped = sorted(k for k in new if k.lower() in known)
    for name, block in new.items():
        if name.lower() not in known:
            existing[name] = block
    out = head.rstrip() + '\n'
    for title, letters in [('A–C', 'abc'), ('D–F', 'def'), ('G–M', 'ghijklm'), ('N–R', 'nopqr'), ('S–Z', 'stuvwxyz')]:
        names = sorted((k for k in existing if sort_key(k)[:1] in letters), key=sort_key)
        out += f'\n## {title}\n' + ''.join('\n' + existing[k] + '\n' for k in names)
    if out.count('\n### ') != len(existing):
        sys.exit('An entry starts with a character outside A–Z; add it to a section by hand.')
    GLOSSARY.write_text(out)
    print(f'{len(existing)} entries; skipped existing: {skipped}')


if __name__ == '__main__':
    main()
