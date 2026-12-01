## 0004: Information architecture and learner progress

- **Status:** Accepted
- **Date:** 2026-11-30
- **Release:** 0.1

### Context

The project owner asked for the site to work as a structured university course combined with an engineering workshop and a research laboratory. The whole destination should be visible from day one, while detailed lessons are written incrementally. They asked for learning content, practical work and project progress to be kept distinct, and for progress to be measurable. PRD §9.4 forbids fabricated progress percentages and allows local persistence only through an explicit tracking mechanism.

### Decision

- **One data file, `docs/.vitepress/curriculum.ts`,** holds the whole structure. The sidebar, the Complete Roadmap page and the Learning Progress page share that data source.
- **Sidebar sections:** Learning Journey; Parts I–VIII; Visual Laboratory; Engineering Workshop; Reference Library; Research Journal. Parts I–VII each have Theory, Implementation and Practice & Experiments groups plus a Part Checkpoint. Part VIII has Research Foundations, Advanced Theory, Implementation Experiments and Research Projects.
- **Item status:** an item with a page is *Available* (a link). An item without one is *Upcoming* (non-clickable text). *Completed* is set only by the learner.
- **Default expansion:** Learning Journey, the current part (`CURRENT_PART`, Part I for Release 0.1) and the Visual Laboratory are expanded; all other sections are visible but collapsed. "Current part" means the part of the current release, a static setting, not one inferred from the learner's progress.
- **Progress tracking:** a "Mark complete" checkbox at the end of every lesson, exercise set, experiment set and checkpoint, stored in the browser's `localStorage`. The Learning Progress page shows counts (never percentages) by kind and by part, the next theory and next implementation lesson independently, completed experiments, checkpoint status and the current milestone (the first part with available work not yet marked complete).
- **Sidebar ✓ marks** come from a generated stylesheet keyed on each item's `data-lesson` attribute, so they survive VitePress re-rendering the sidebar without DOM observers.
- **Checkpoints for Parts I–VII sit after their groups,** as siblings of Practice & Experiments. Part VIII uses the research groups listed above.

### Alternatives considered

| Alternative | Why not |
| --- | --- |
| Stub pages for every upcoming lesson | Over 130 near-empty pages; they would look written and dilute search |
| Show only Part I | Hides the destination, which the owner explicitly wanted visible |
| Infer progress from page visits or scroll depth | Visiting is not understanding; contradicts PRD §9.4 |
| Server-side or account-based progress | No backend exists; local storage is enough for one learner |
| Expand the part the learner is currently in, computed in the browser | Needs DOM manipulation of VitePress's sidebar state; a static current-release part is predictable |

### Consequences

- Publishing a lesson means writing its page and adding its `link` in `curriculum.ts`.
- Marks are stored in the current browser. Use the Learning Progress page to export or import them across browsers, or clear the site’s data to remove local marks.
- Upcoming titles are a plan and may change; published URLs should not.
