---
title: Neural Network Exercises
---

# Neural Network Exercises

Attempt each exercise before opening its answer. These exercises connect all nine Part IV theory lessons with the eight implementation lessons. Keep the [Neural Network Playground](/visual-lab/neural-network-playground) open for the architecture questions; its predefined demonstration is separate from your Rust experiment.

## A. Compute a neuron and its gradients

1. Inputs are $x=[1,2]$, weights $w=[3,-1]$, bias $b=0.5$. Compute the preactivation $z=x\cdot w+b$ and the tanh output (an approximate value is enough).
2. Let target $t=0$ and loss $L=z^2$. Give the derivative of $L$ with respect to each weight and the bias. Distinguish this identity-output example from the tanh neuron in question 1.
3. Two examples have preactivations $z_1=1$ and $z_2=3$, both targets zero. Compare the bias gradient of their sum squared error with their mean squared error.

::: details Answers
1. $z=1\times3+2\times(-1)+0.5=1.5$; $\tanh(1.5)\approx0.9051$.
2. $dL/dz=2z=3$. Thus $dL/dw=[3,6]$ and $dL/db=3$. With tanh, multiply by its local slope and use the tanh output in the squared loss instead.
3. Sum: $2(1)+2(3)=8$. Mean over the two outputs: $8/2=4$. The shared bias accumulates contributions from both examples.
:::

## B. Shapes and parameter sharing

4. A batch is `[7,3]`, weights are `[3,5]` and bias is `[5]`. Give every output and parameter-gradient shape.
5. Count the adjustable numbers in an MLP with widths `[3,5,2]`, including biases.
6. Explain why putting two affine layers back-to-back without an activation cannot represent more functions than one affine layer.
7. If you clone one `Var` twice, do you have two independently trainable numbers? Why does this matter to `parameters()`?

::: details Answers
4. Output `[7,5]`, weight gradient `[3,5]`, bias gradient `[5]`. The bias gradient sums across the seven rows; it is not `[7,5]`.
5. $(3\times5+5)+(5\times2+2)=32$.
6. $(XW_1+b_1)W_2+b_2=X(W_1W_2)+(b_1W_2+b_2)$. The effective weight and bias still form one affine map.
7. No. A cloned handle shares the same leaf. An optimizer expects distinct leaves once each; listing a clone twice would apply two updates to the same values.
:::

## C. Losses and update rules

8. Prediction `[1,3]` and target `[0,1]`: calculate MSE and its gradient.
9. Two equal logits represent two classes. What is cross-entropy for either class? What is the derivative with respect to both logits if class zero is correct?
10. With $p=1$, gradient $g=2$, learning rate $0.1$, what is the plain SGD update? With velocity initially zero and momentum $0.5$, what happens on the next gradient $g=-1$?
11. Why add epsilon to Adam's denominator? Does that make NaN gradients safe?
12. Why is the weight decay in this implementation called coupled L2 decay rather than AdamW?

::: details Answers
8. MSE $(1+4)/2=2.5$; gradient $[1,2]$.
9. Probabilities $[1/2,1/2]$, loss $\ln 2$. Gradient $[-1/2,1/2]$ for one example.
10. First velocity $v=2$, $p=0.8$. Next $v=0.5\times2-1=0$, so $p$ stays $0.8$.
11. It avoids division by zero when the second moment is zero. It does not repair NaN; NaN propagates into the parameter and must remain visible.
12. The SGD implementation adds $\lambda p$ to the gradient before momentum for matrix weights. The implemented Adam has no weight decay. Decoupled decay and AdamW are different algorithms, not alternate names for this update.
:::

## D. Predict, run, explain

13. Predict the gradient of ReLU at `-0.0` under our chosen convention. Run `nn_activations` with `-0.0` added.
14. Predict what happens to XOR with identity activations or all-zero weights, then run the two variants from [Training Experiments](/course/part-4/practice/experiments).
15. Predict how many optimizer steps an epoch uses for ten examples at batch size four. Why must epoch training loss weight each batch by its size?
16. Read `Standardizer::fit`. Which rows may it inspect? Why is it incorrect to refit it independently on the test set?

::: details Answers
13. Zero. ReLU's derivative at zero is a convention because no unique derivative exists there. The test asserts the convention, rather than using a central difference across the kink.
14. Both variants finish at loss approximately $\ln 2$ and accuracy 0.5 in the stated runs. The identity model lacks XOR's required nonlinear separation. The all-zero model is a dead start. Hidden activations and output weights are zero, and the two class counts balance, so every gradient is zero on each full batch.
15. Three steps for batches of four, four and two. Equal weighting would give each of the last two examples twice as much influence in the reported epoch mean. Each batch's gradient remains its own mean.
16. Training rows only. Test statistics would influence preprocessing, so the reported result would no longer measure a pipeline fitted without test information.
:::

## E. Investigate the contracts

17. Why does MSE reject target shape `[4]` for prediction `[4,1]`, even though tensor broadcasting could combine them?
18. Why can shifted logits `[0,-1000]` produce a useful cross-entropy, while `[0,-infinity]` is refused?
19. Early stopping selected epoch 12 but ended at epoch 20. Which parameters are returned? Can the existing Adam state resume epoch 12 exactly?
20. Explain the difference between loss measured during an epoch and validation loss measured afterward.

::: details Answers
17. Broadcasting would produce `[4,4]`, comparing pairs that were not intended. A valid tensor operation can still be an invalid modelling operation.
18. The first keeps finite log probabilities even if exp(-1000) underflows. The second cannot represent the finite shifted calculation; multiplying zero one-hot entries by minus infinity could generate NaN. The API returns an error instead.
19. With patience enabled, the best recorded validation parameters, from epoch 12. The optimizer's moments and powers still belong to epoch 20, so make a new optimizer for additional training; exact continuation needs a complete state checkpoint, beyond this part.
20. During training, every batch may see different parameter values. Afterward, validation evaluates one fixed model snapshot without updates. These averages need not match even on the same data.
:::

## Completion criteria

- [ ] Attempt all answers before opening the details.
- [ ] Explain the shape of every gradient in a batch linear layer.
- [ ] Distinguish representation, optimization and generalization failures.
- [ ] Run one controlled variant and record its seed, command and result.
- [ ] Continue to the [Part IV Checkpoint](/course/part-4/practice/checkpoint).

## Next {#next}

Continue to [Training Experiments](/course/part-4/practice/experiments).
