# Neural Network Playground

The network here takes two numbers, passes them through one layer of **hidden units**, and outputs a probability $p$ that the point belongs to class 1.

- Each hidden unit computes $h = \tanh(w_1 x_1 + w_2 x_2 + b)$, where the **weights** $w_1, w_2$ and the **bias** $b$ are numbers that training adjusts.
- The output squeezes a weighted sum of the hidden units into the range 0 to 1 with the **sigmoid** function, $\sigma(z) = 1 / (1 + e^{-z})$.
- The **loss** (mean binary cross-entropy) is one number that says how wrong the predictions are. Each training step moves every weight against its gradient.

Part IV, Neural Networks, teaches all of these pieces. For the descent step itself, see the [Gradient Explorer](/visual-lab/gradient-explorer).

<NeuralNetworkPlayground />

## Guided experiments

The numbers below were measured with this playground’s own code. Unless a step says otherwise, use seed 1. The settings reproduce the run in the same JavaScript environment, though the last digits can differ across engines.

1. **Learn XOR.** Class 1 means the two inputs have different signs. With 4 hidden units and rate 0.5, the loss starts at about $0.782$. Press "100 steps" five times: it falls to about $0.005$.
2. **Too few units.** Set 1 hidden unit and train for 2000 steps. The loss stops near $0.479$, with 3 of 4 points correct. With one hidden unit, the network’s score is a monotone function of one linear projection of the input. If the class threshold is crossed, it is crossed on a straight line.
3. **Rate too large.** Choose 2 hidden units, rate 10, and train for 500 steps. The loss is stuck near $0.899$, worse than at the start ($0.818$). Return to rate 0.5 and repeat. *(Theory: [derivatives and direction](/course/theory/02-derivatives#_7-where-derivatives-are-used-in-deep-learning).)*
4. **A curved boundary.** Choose the disc and ring with 4 units and rate 0.5. After 2000 steps all 80 points are correct and the loss is about $0.0095$. Try 2 units: after 2000 steps it stays near $0.199$.
5. **The role of luck.** Change the seed and repeat experiment 3. With seed 2, the same large rate reaches a loss below $0.001$ within 500 steps. Why is one run not enough evidence for a claim about learning rates?

## What the playground does not show

- It trains on every point at each step. Its reported loss and accuracy describe the training set. Assessing generalization requires separate data.
- It runs TypeScript in your browser, not your Rust engine. Its hand-written gradients are tested against central differences, the method from the [implementation lesson](/course/implementation/01-numerical-derivatives).
