## 0017: Use the UCI Iris dataset for the end-to-end capstone

- **Status:** Accepted
- **Release:** Part VIII
- **Date:** 2026-12-25

### Context

Every training run in the course used data the lessons generate (XOR, spirals, small fixed tensors). The PRD's Part VII goal is a coherent system, and nothing yet showed the learner's engine working end to end on measured data: reading a file, splitting it, scaling it, training through the Part VII engine, saving and reloading the model. The course prints every file in full and builds with no data-loading dependency, so the dataset must be small enough to print, redistributable, and usable with the standard library.

### Decision

Add a capstone, [Capstone: Iris Classifier](/course/part-8/implementation-experiments/iris-capstone), with a theory companion, [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation), using the Iris dataset (R. A. Fisher, 1936) as distributed by the UCI Machine Learning Repository, [doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76).

- **Licence.** The repository page states that the dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0), which permits redistribution with credit. The lesson, the shared module's doc comment and the bibliography give the attribution.
- **Bytes.** The lesson prints `iris.data` from the repository's `iris.zip` unchanged as `crates/deriva-engine/data/iris.csv` (4,551 bytes, SHA-256 `6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`). The known differences from Fisher's paper (rows 35 and 38) and the duplicate rows are stated, not corrected, so results stay comparable with other uses of the file.
- **Placement.** The data file, a shared module (`examples/support/iris.rs`), one example and one integration test go into `crates/deriva-engine`. No engine source, manifest or dependency changes, and `Cargo.lock` is unchanged. The lesson sorts last among the implementation lessons, so `verify:code` replays it after every other file exists.
- **Evaluation.** A seeded 120/30 split with every setting fixed before the first run, no early stopping, and the held-out count reported out of 30 with the class counts and the confusion matrix. The theory page records the spread over split seeds 1 to 20.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| UCI Optical Recognition of Handwritten Digits (8×8) | A more interesting task with 64 features, but 5,620 rows: far too large to print as a complete file in a lesson. |
| Another synthetic dataset | Already covered by Parts IV and VII; it cannot show reading and validating a real file or data-quality issues. |
| Wine or breast-cancer datasets from the same repository | Also small and CC BY 4.0, but larger (178 rows × 13 features, 569 × 30) with less familiar features. Iris is smaller than either and still has three classes, one pair of which is not linearly separable. |
| Download the file at run time | Avoids printing 150 rows, but needs network access in tests and a hash check, and the course rule is that lessons contain every file. |
| Use `bezdekIris.data`, which corrects rows 35 and 38 | Closer to Fisher's paper, but results would no longer be comparable with work that uses `iris.data`; the lesson offers it as an experiment instead. |
| A `csv` crate dependency | Handles quoting the file does not need; the course adds dependencies only with a justified milestone. |

### Consequences

Learners see their engine reach 27 of 30 held-out flowers on the default split, and learn from the theory page why that one number is coarse and split-dependent. The capstone's recorded output depends on transcendental functions through 60 epochs of training; it prints four decimals and counts so that small platform differences are unlikely to change it, and Linux CI compares it exactly. The archive stays model-only, so the lesson explains that a program loading the model must rebuild the same scaler. The dataset's own description calls it an "exceedingly simple domain", so the capstone shows that the pipeline works, not that depth is needed.
