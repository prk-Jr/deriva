#!/usr/bin/env python3
"""Publish a verified part: merge its hand-off files and switch on its links.

Usage:
  python3 authoring/tools/publish.py PART FIRST_ADR SLUG [--dry-run]
  e.g. python3 authoring/tools/publish.py IV 0010 neural-networks --dry-run

Reads authoring/work/additions/part-N/ (N = 4 for IV, ...) and:
  - appends notation, algorithms, technology-decision and bibliography
    sections and rust-concepts rows to docs/reference/*.md,
  - appends research findings to docs/research-notes/findings.md,
  - writes each `## ` section of decisions.md as research/decisions/NNNN-SLUG.md
    (numbered from FIRST_ADR), includes it on docs/architecture/decisions.md
    and lists it in research/decisions/README.md,
  - sets `link` in docs/.vitepress/curriculum.ts for every manifest entry of
    the part whose page exists. Missing pages are reported and stay Upcoming.

Run merge_glossary.py separately. Run only after the part passed review
(see authoring/HANDOFF.md). Review the diff afterwards; this edits in place.
Not idempotent: running it twice appends twice.
"""
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AUTHORING = REPO / 'authoring'
PARTS = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']

args = [a for a in sys.argv[1:] if a != '--dry-run']
DRY = '--dry-run' in sys.argv
if len(args) != 3:
    sys.exit(__doc__)
part, first_adr, slug = args
n = PARTS.index(part) + 1
ADD = AUTHORING / 'work' / 'additions' / f'part-{n}'
writes = {}


def read(rel):
    return writes.get(rel, (REPO / rel).read_text())


def write(rel, text):
    writes[rel] = text


def addition(name):
    p = ADD / name
    return p.read_text().strip() if p.exists() else ''


def insert_before(rel, marker, new):
    text = read(rel)
    if text.count(marker) != 1:
        sys.exit(f'{rel}: expected one "{marker.strip()}", found {text.count(marker)}')
    write(rel, text.replace(marker, new + marker))


def table_rows(text):
    rows, in_table, skip = [], False, 0
    for line in text.split('\n'):
        if not line.startswith('|'):
            in_table = False
            continue
        if not in_table:
            in_table, skip = True, 2
        if skip:
            skip -= 1
            continue
        rows.append(line)
    return rows


def section(text, title):
    body = re.sub(r'(?m)^#{1,4} .*$', '', text).strip()
    return f'\n## Part {part} {title}\n\n{body}\n' if body else ''


if addition('notation.md'):
    insert_before('docs/reference/notation.md', '\n## Reading tips', section(addition('notation.md'), 'notation'))
rows = table_rows(addition('rust-concepts.md'))
if rows:
    insert_before('docs/reference/rust-concepts.md', '\n\n## Upcoming', '\n' + '\n'.join(rows))
if addition('algorithms.md'):
    insert_before('docs/reference/algorithms.md', '\n## Upcoming', section(addition('algorithms.md'), 'algorithms'))
if addition('technology-decisions.md'):
    insert_before('docs/reference/technology-decisions.md', '\nCandidates are not commitments.',
                  section(addition('technology-decisions.md'), 'decisions'))
if addition('bibliography.md'):
    rel = 'docs/reference/bibliography.md'
    write(rel, read(rel).rstrip() + '\n' + section(addition('bibliography.md'), 'sources'))
if addition('research.md'):
    rel = 'docs/research-notes/findings.md'
    body = re.sub(r'(?m)^#{1,3} (.*)$', r'### \1', addition('research.md'))
    write(rel, read(rel).rstrip() + f'\n\n## Part {part} findings\n\n{body}\n')

for i, block in enumerate(re.split(r'(?m)^(?=## )', addition('decisions.md'))[1:]):
    number = f'{int(first_adr) + i:04d}'
    title = re.sub(r'^(\d{4}|NNNN):\s*', '', block.split('\n', 1)[0][3:].strip())
    name = f'{number}-{slug}' + (f'-{i + 1}' if i else '') + '.md'
    write(f'research/decisions/{name}', f'## {number}: {title}\n\n' + block.split('\n', 1)[1].strip() + '\n')
    rel = 'docs/architecture/decisions.md'
    write(rel, read(rel).rstrip() + f'\n\n<!--@include: ../../research/decisions/{name}-->\n')
    insert_before('research/decisions/README.md', '\n\nThe documentation site includes',
                  f'\n| [{number}]({name}) | {title} | Accepted |')

# Curriculum links: replace each published title inside the part's block.
rel = 'docs/.vitepress/curriculum.ts'
text = read(rel)
start = text.index(f"    id: '{part}',")
end = text.index(f"    id: '{PARTS[n]}',") if n < len(PARTS) else text.index('export const visualLab')
block = text[start:end]
linked, missing = 0, []
for entry in json.loads((AUTHORING / 'manifest.json').read_text()):
    if entry['part'] != part:
        continue
    if not (REPO / ('docs' + entry['path'] + '.md')).exists():
        missing.append(entry['path'])
        continue
    title = entry['title'].replace("'", "\\'")
    link = entry['path']
    before = block
    if entry['group'] == 'Checkpoint':
        block = block.replace(f"{{ title: '{title}' }}", f"{{ title: '{title}', link: '{link}' }}")
    elif entry['group'].startswith('Practice'):
        block = re.sub(r"(exercises|experiments)\('" + re.escape(title) + r"'\)",
                       lambda m: f"{m[1]}('{title}', '{link}')", block, count=1)
    else:
        key = {'Theory': '      theory(', 'Implementation': '      implementation('}.get(
            entry['group'], f"title: '{entry['group']}'")
        at = block.index(key)
        quoted = f"'{title}'"
        j = block.index(quoted, at)
        block = block[:j] + f"@{{ title: {quoted}, link: '{link}' }}" + block[j + len(quoted):]
    linked += block != before


def unwrap(m):
    if '@' not in m[2]:
        return m[0]
    body = re.sub(r"(?m)(^|[(,]\s*)'([^']+)'", r"\1{ title: '\2' }", m[2]).replace('@', '')
    return body if m[1] else '[' + body + ']'


block = re.sub(r"(\.\.\.)?upcoming\(((?:[^()']|'[^']*')*)\)", unwrap, block)
block = re.sub(r'\(\n\s*\n', '(\n', block)
block = re.sub(r',\n\s*,\n', ',\n', block)
if '@' in block:
    sys.exit('curriculum rewrite left a marker; edit curriculum.ts by hand')
write(rel, text[:start] + block + text[end:])

print(f'Part {part}: {linked} curriculum links; missing pages: {missing or "none"}')
for rel in sorted(writes):
    print(('would write ' if DRY else 'wrote ') + rel)
    if not DRY:
        (REPO / rel).parent.mkdir(parents=True, exist_ok=True)
        (REPO / rel).write_text(writes[rel])
if not DRY:
    print('Now check: cd docs && node -e "import(\'./.vitepress/curriculum.ts\')" && npm run build && npm run check:links')
