# Start Here

Deriva takes you from basic mathematical intuition to a working deep-learning engine you have written yourself in Rust. Each piece is explained before it is built.

The sidebar shows the **whole journey**, eight parts from functions and derivatives to GPU kernels and deep-learning systems, so you can always see where you are heading. All eight parts are available, starting with mathematical foundations in Part I.

::: tip Who this is for
Programmers who are comfortable reading code but whose mathematics is rusty or was never formal. Every symbol is introduced before it is used, and every new term is collected in the [glossary](/glossary/).
:::

## What to do first

Begin Part I in this order:

1. [Understanding Functions](/course/theory/01-functions). Try the explorer embedded in the lesson.
2. [Understanding Derivatives](/course/theory/02-derivatives). Answer its knowledge checks.
3. [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) and [Floating-Point Precision](/course/theory/07-floating-point-precision).
4. [Rust Building Blocks](/course/theory/08-rust-building-blocks).
5. [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives). Create each file, then run every command.
6. Practise: [Foundations Exercises](/course/practice/foundations-exercises) and [Numerical Accuracy Experiments](/course/practice/numerical-accuracy-experiments).
7. Test yourself with the [Part I Checkpoint](/course/practice/part-1-checkpoint).

Track what you have finished on [Learning Progress](/course/progress).

After the first implementation, read [The Chain Rule](/course/theory/03-the-chain-rule), [Partial Derivatives](/course/theory/04-partial-derivatives) and [Gradients](/course/theory/05-gradients), then build [Numerical Gradients](/course/implementation/02-numerical-gradients) and [Gradient Descent](/course/implementation/03-gradient-descent).

## The two tracks

- The **theory track** explains a concept: what it is, why it exists, what it is called and why, the notation, and the mistakes people commonly make.
- The **implementation track** builds the concept in Rust, file by file. It explains why each language feature and library is used, and which simpler alternatives were rejected and why. It shows how to run each step and what the output looks like.

Read [How to Use This Course](/course/how-to-use) for the learning cycle, lesson statuses and progress tracking. See the [Complete Roadmap](/course/roadmap) for every part and lesson.

::: info You write the code
The repository does not contain the Rust engine. You build it from the implementation lessons, which give every file in full along with the reasoning behind each choice. The lesson replay compiles the complete files, runs their portable tests and compares recorded deterministic outputs. The GPU lessons give separate commands for the opt-in Metal tests and identify the hardware used for their observations.
:::
