# How to Use This Course

## The learning cycle

Every topic follows the same eight steps, so you always know what comes next:

1. **Theory.** The mathematics, terminology and motivation.
2. **Visual exploration.** Interactive graphs and diagrams.
3. **Technology decisions.** Which tools we need, why, and what the alternatives are.
4. **Implementation.** Build it incrementally in Rust.
5. **Execution.** Run real programs with documented commands.
6. **Testing.** Check mathematical correctness and software behaviour.
7. **Inspection.** Look at what the implementation actually computed.
8. **Experimentation.** Change things, observe, and record what you learn.

## Parts, tracks and lessons

The course is divided into eight **parts**. Parts I–VII each have:

- **Theory**: concepts, terminology and notation.
- **Implementation**: build it in Rust, file by file.
- **Practice & Experiments**: use what you learned *on your own*. Exercises check understanding; experiments have you predict, measure and record.
- **A checkpoint**: can you explain the concepts, implement the key algorithms, debug a broken implementation and justify the design, all without the course open?

Part VIII is research: foundations, advanced theory, implementation experiments and projects.

Around the parts sit the **Visual Laboratory** (interactive instruments), the **Engineering Workshop** (how the Rust project is organised, tested and released), the **Reference Library** and the **Research Journal**.

- **Theory lessons** explain concepts and terminology. That includes Rust's own: [Rust Building Blocks](/course/theory/08-rust-building-blocks) explains closures, traits and `Result` before the implementation uses them.
- **Implementation lessons** list their theory prerequisites at the top, and link back to specific theory sections at the point where each idea is used.

You can finish a theory lesson without doing its implementation, and come back to the implementation later. Within a part you do not have to follow the numbers strictly: each implementation lesson says exactly which theory it needs.

## Lesson status

The sidebar and the [Complete Roadmap](/course/roadmap) mark every lesson:

| Mark | Status | Meaning |
| --- | --- | --- |
| <span class="dv-item dv-available"></span> | **Available** | Written and ready to study. Click to open. |
| <span class="dv-item dv-legend-done"></span> | **Completed** | You marked it complete (see below). |
| <span class="dv-item dv-upcoming"></span> | **Upcoming** | Planned for a future release. Listed so you can see the destination; not clickable yet. |

Upcoming lessons are a plan, not a promise of exact titles. The curriculum can change as earlier parts teach us what is needed.

## Tracking your progress

At the end of every lesson, exercise set, experiment set and checkpoint there is a **Mark complete** checkbox. Tick it when you have met the *completion criteria*, the checklist just above it. The item then shows a ✓ in the sidebar and on the roadmap, and counts on your [Learning Progress](/course/progress) page, which also shows your current milestone and what to study next.

- Theory and implementation lessons are tracked separately.
- Nothing is marked automatically, and the course shows no percentages. Only you can judge whether you understood a lesson.
- Progress is saved in this browser only (in its local storage). It does not follow you to another browser or device, and clearing site data removes it.
- Use **Download progress** on Learning Progress to save a JSON backup. Use **Import progress** on that page to add those completion marks to the ones already saved in this browser.

## Working with the code

1. Install Rust with [rustup](https://rustup.rs/) and Node.js 22.18 or newer.
2. Run the course site from the repository root with `cargo run-docs` (or `cd docs && npm run dev`).
3. In each implementation lesson, create the files exactly as shown. A code block titled with a file path is that file's complete contents.
4. Run each command shown and compare with the expected output. The last digits of floating-point output can differ on other platforms; [Floating-Point Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits) explains why.

## When you get stuck

- Every implementation lesson has a **Common mistakes and debugging** table.
- The [glossary](/glossary/) defines every term, with a link to where it is introduced.
- [Mathematical Notation](/reference/notation) and [Rust Concepts](/reference/rust-concepts) are quick references for symbols and language features.
- The repository's [`deriva/`](https://github.com/prk-Jr/deriva/tree/main/deriva) folder is the finished product, the engine this course builds, generated from the lessons. Later parts replace earlier files, so to compare mid-course, write the product as it stands after your part: from `docs/`, run `npm run product:snapshot -- --through III --out ../../deriva-after-part-3`. It contains every file the implementation lessons print, including their tests, so build each lesson yourself first. Checkpoint and exercise solutions are not in it; they stay on their own pages.
