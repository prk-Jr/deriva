# Research Questions

Questions Deriva sets out to answer by experiment. Each moves from **open** to **investigated** once an experiment has been run and recorded. Questions for later parts wait until the engine has the code to test them.

| # | Question | Experiment | Part | Status |
| --- | --- | --- | --- | --- |
| Q1 | Does a smaller step always give a better derivative estimate? | Compare forward and central errors across $h = 10^{-1} \dots 10^{-12}$ | I | Investigated: [experiment 0001](/research-notes/0001-step-size) |
| Q2 | How does the best step depend on $x$? | Repeat Q1 at $x = 1, 100, 10000$ | I | Investigated: [practice experiment 2](/course/practice/numerical-accuracy-experiments#experiment-2) |
| Q3 | Does dividing by the realised step `(x + h) - x` reduce rounding error? | Compare both denominators | I | Investigated: [practice experiment 5](/course/practice/numerical-accuracy-experiments#experiment-5-—-does-dividing-by-the-realised-step-help) |
| Q4 | Do finite differences agree with automatic differentiation, and to what tolerance? | Gradient checking on scalar graphs | II | Investigated: [scalar gradient-check experiment](/course/part-2/practice/experiments) |
| Q5 | Does memory layout affect tensor performance? | Compare contiguous and strided layouts | III | Investigated: [tensor layout experiments](/course/part-3/practice/experiments) |
| Q6 | Does Rayon improve tensor operations, and from what size? | Compare sequential and parallel implementations | V | Investigated: [CPU benchmark](/course/part-5/implementation/05-benchmarking-cpu-execution) |
| Q7 | How does GPU transfer overhead affect performance? | Compare CPU execution and GPU execution, including transfers | VI | Investigated: [GPU benchmark](/course/part-6/implementation/06-cpu-gpu-backend-comparison) |
| Q8 | Does operator fusion help? | Compare fused and unfused operations | VII | Investigated for eligible schedules: [fusion experiment](/course/part-7/practice/experiments) |

## Adding a question

Phrase it so that an experiment can answer it, and say what result would change a decision. "Is Rayon good?" cannot be tested. "Is parallel element-wise addition faster than sequential for tensors above 10⁶ elements on this machine?" can.
