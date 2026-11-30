# Experiments

Deriva tracks what has been **discovered**, not only what has been implemented. The research journal has four parts:

- [Research Questions](/research-notes/questions): what we want to find out.
- **Experiments** (this page): how each question was tested, with the raw observations.
- [Observations & Findings](/research-notes/findings): what the experiments established.
- [Future Investigations](/research-notes/future): questions waiting for a later part.

Each experiment entry records a question, a hypothesis, an experiment that was actually performed, what was observed, and what it means.

## Entries

| # | Question | Release | Status |
| --- | --- | --- | --- |
| [0001](/research-notes/0001-step-size) | Does a smaller step always give a better derivative estimate? | 0.1 | Performed |

## Writing an entry

Copy this template into `research/experiments/NNNN-short-name.md`, then add a page in `docs/research-notes/` that includes it with a VitePress markdown-include comment. Copy `docs/research-notes/0001-step-size.md` as a starting point.

```markdown
# NNNN — The question, phrased as a question

- **Date:**
- **Release:**
- **Status:** Planned | Performed

## Question
## Hypothesis
What do you expect, and which theory predicts it?

## Method
The exact command or code, and the environment (OS, CPU, Rust version).

## Observations
Copy real output. Never estimate or invent numbers.

## Conclusion
Was the hypothesis supported? What did you learn?

## Follow-up questions
```

::: warning Honesty rule
Only an experiment that has actually been run may be marked *Performed*. Planned experiments and illustrative examples must be labelled as such.
:::
