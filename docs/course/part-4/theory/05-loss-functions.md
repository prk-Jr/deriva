---
track: theory
lesson: Part IV · Theory lesson 5
status: available
prerequisites:
  - text: Layers and Networks
    link: /course/part-4/theory/04-layers-and-networks
companions:
  - text: Loss Functions
    link: /course/part-4/implementation/04-loss-functions
---

# Loss Functions

<LessonMeta />

A network gives predictions; a loss gives one number to minimize. This is where the training objective becomes concrete. The choice of reduction, target shape and numerical formula affects every gradient produced by the network.

## Learning objectives

- Compute mean squared error and class cross-entropy with explicit reductions.
- Distinguish logits, probabilities, log probabilities and class predictions.
- Derive the softmax cross-entropy gradient.
- Explain shifted log-softmax and why it need not differentiate the maximum.
- Identify overflow, invalid shapes and non-finite loss cases.

## 1. Choose what an error means {#objective}

A **target** is the desired answer supplied with a training example. In **regression**, it is a real-valued quantity, such as a temperature. In **classification**, it identifies one category from a finite list. A class label such as 2 is an index, not a claim that its class is numerically twice class 1.

A loss is a scalar-valued function of predictions and targets. Calling it $L$ does not make it the only possible measure of quality. A loss supplies a differentiable training signal; a separate metric can describe the decisions made with that signal. We will use accuracy for classification evaluation.

## 2. Mean squared error {#mean-squared-error}

Let $P$ be the prediction tensor, $T$ a target tensor of the **same shape**, and $N$ their common element count. Flattening their positions into index $k$,

$$L=\frac1N\sum_{k=1}^{N}(P_k-T_k)^2,\qquad
\frac{\partial L}{\partial P_k}=\frac{2}{N}(P_k-T_k).$$

"Squared" makes negative and positive residuals both contribute non-negative error. "Mean" makes the scale depend on the typical element error rather than simply the tensor's size. This implementation averages over **all elements**, including output columns, not only over examples.

For $P=[1,3]$ and $T=[0,1]$, the residual is $[1,2]$, squared residual $[1,4]$, loss $2.5$ and gradient $[1,2]$. These are hand calculations, not quoted program output.

We deliberately refuse target broadcasting in this loss. A target of shape $[B]$ paired with predictions $[B,1]$ could broadcast to $[B,B]$, comparing every prediction with many targets. Broadcasting is useful for a bias and dangerous here because it can hide a mistaken label shape. An empty tensor has no mean and must report an error.

## 3. Scores become probabilities {#softmax}

For classification, let $B$ be the number of examples and $C$ the number of classes. The network returns **logits** $Z$ of shape $[B,C]$: arbitrary real scores, one per class. For row $r$, **softmax** assigns probability

$$p_{rj}=\frac{e^{Z_{rj}}}{\sum_{k=0}^{C-1}e^{Z_{rk}}}.$$

$j$ names the class of interest; $k$ visits all classes numbered 0 through $C-1$, matching Rust class labels. Equations number example rows from 1 through $B$; Rust row indices begin at 0. Every exponential is positive and dividing by their sum makes the row probabilities sum to 1 in exact arithmetic. Adding the same finite constant to every logit in a row leaves its probabilities unchanged.

A **prediction** is a decision derived from these scores. Here it is the index with the largest score, called **argmax**. Since the exponential is increasing and each row has a common denominator, the largest logit also has the largest softmax probability. Argmax itself is not the differentiable loss and is not part of the training graph.

## 4. Cross-entropy selects the correct class {#cross-entropy}

Let $y_r$ be the correct class index of row $r$. For the code's zero-based class labels, $0\leq y_r<C$. The mean class cross-entropy is

$$L=-\frac1B\sum_{r=1}^{B}\ln p_{r,y_r}.$$

$\ln$ is the natural logarithm. A probability near 1 for the correct class gives loss near zero; a probability near zero is penalized strongly. The logarithm converts a product of probabilities across independent examples into a sum, giving a negative average log-probability objective.

For a uniform prediction over two classes, the per-example loss is $\ln 2\approx0.6931$, regardless of which class is correct. Uniform over three classes gives $\ln 3$, not the same baseline. Accuracy could be unchanged while this loss changes, because the confidence assigned to the chosen class changes.

A **one-hot** target represents one class index as a vector: class 1 among three classes becomes $[0,1,0]$. Multiplying it by a row of finite log probabilities and summing selects the correct class. This representation is convenient with our existing tensor operations, but allocates $B C$ numbers. An indexed gather would avoid that allocation; it requires another differentiable primitive, so we defer it.

## 5. Shift before taking exponentials {#stability}

Directly exponentiating logits near 1000 overflows `f64`, even though their probabilities could be entirely ordinary. Computing `ln(softmax(...))` can also take the log of a probability rounded to zero. Compute log probabilities directly instead.

For each row, take the largest finite score $m_r=\max_j Z_{rj}$ and shifted scores $S_{rj}=Z_{rj}-m_r$. Then

$$\log p_{rj}=S_{rj}-\ln\left(\sum_{k=0}^{C-1}e^{S_{rk}}\right).$$

At least one shifted score is zero and all are non-positive. Thus the exponentials cannot overflow, and the sum is at least 1 for a finite nonempty row. A small exponential may underflow to zero; this need not make its log probability infinite, because we subtract the log of the total from its **shifted logit**, rather than taking a logarithm of that tiny exponential.

For scores $[1000,1000]$, shifted scores are $[0,0]$ and the two log probabilities are both $-\ln2$. No enormous intermediate exponential is necessary.

The shift is stored as a `Var::constant` snapshot, so the graph does not differentiate through max. This is valid because a shared row shift cancels algebraically: it changes neither probabilities nor the mathematical loss for any fixed finite shift. Differentiating the shifted expression while holding that shift fixed already gives the desired log-softmax derivative. Even when the row maximum ties, no derivative of the tied maximum is needed.

Stability has a domain and limits. This implementation rejects NaN, infinite logits and any non-finite shifted values with a `NotFinite` error before exponentiating; it does not turn them into plausible probabilities. Even two finite logits can have a difference beyond the representable range, such as opposite `f64` extremes; shifting cannot rescue that subtraction. Multiplying a one-hot zero by an infinite log probability is also invalid. Tests and finite-loss checks must handle these cases; "stable" is not a promise to represent every mathematical real number.

## 6. Derive the gradient {#gradient}

For one row, let $q_j$ be its one-hot target and suppress the row subscript to keep the algebra readable. The row loss is

$$\ell=-\sum_{j=0}^{C-1}q_j Z_j+\ln\left(\sum_{k=0}^{C-1}e^{Z_k}\right),$$

because $\sum_jq_j=1$. With respect to logit $Z_j$, the first term contributes $-q_j$ and the logarithm term contributes $e^{Z_j}/\sum_ke^{Z_k}=p_j$. Averaging over rows gives

$$\frac{\partial L}{\partial Z_{rj}}=\frac{p_{rj}-q_{rj}}{B}.$$

This exposes the useful learning signal: reduce the scores of overpredicted wrong classes and increase the correct class score. With one uniform binary example labeled class 1, the gradient is $[0.5,-0.5]$. The components in each row sum to zero, consistent with the fact that adding a common score changes nothing.

Autograd obtains this rule by composing existing operations; we do not add a fused custom derivative in Part IV. Finite differences on nontrivial multirow, multiclass examples check that the composition and reduction are correct.

## 7. Where probability and prediction differ {#metrics}

**Accuracy** is correct predictions divided by number of examples. It ignores how certain a prediction was. Moving class probabilities from $[0.51,0.49]$ to $[0.99,0.01]$ does not change the predicted class, but changes the loss substantially depending on the target.

A model can have high training accuracy and fail on new data. Loss choice is part of task design, not proof that the trained model is useful. The [training lesson](./07-training-and-evaluation) separates training, validation and test evidence.

The [browser playground](/visual-lab/neural-network-playground) uses one sigmoid probability with **binary** cross-entropy. Our Rust example uses two logits with multiclass cross-entropy, even for XOR. Their losses describe related objectives, but their parameterization and implementation differ. Do not expect identical printed numbers.

## Key ideas {#key-ideas}

- A loss is a scalar function of predictions and targets that supplies a differentiable training signal. A separate metric, such as accuracy, describes the decisions made with that signal.
- Mean squared error averages $(P_k-T_k)^2$ over all elements, with gradient $\frac{2}{N}(P_k-T_k)$. The target must have the predictions' shape: this loss refuses broadcasting.
- Softmax turns a row of logits into probabilities that sum to 1 in exact arithmetic. The prediction is the argmax, which is not part of the training graph.
- Mean class cross-entropy is $L=-\frac1B\sum_{r=1}^{B}\ln p_{r,y_r}$. A uniform prediction over two classes gives $\ln 2\approx0.6931$ per example.
- Log probabilities are computed directly after subtracting each row's largest score, so the exponentials cannot overflow. The shift is a constant, so the graph does not differentiate through max; non-finite logits are rejected with a `NotFinite` error.
- The gradient with respect to the logits is $\frac{p_{rj}-q_{rj}}{B}$: lower the overpredicted wrong classes and raise the correct one. Autograd obtains it by composing existing operations.

## Common misconceptions

- **Cross-entropy expects probabilities here.** It expects logits; applying softmax first would train a different computation.
- **MSE's mean always divides by batch size only.** Our function divides by every predicted scalar element.
- **Argmax is how gradients choose the correct class.** The log-probability loss supplies gradients; argmax is a later decision.
- **Subtracting a maximum guarantees finite results for all floats.** Non-finite inputs and extreme finite differences still need checking.

## Knowledge check

**Conceptual.** Why can accuracy remain fixed while cross-entropy falls?

**Mathematical.** For one row with probabilities $[0.2,0.3,0.5]$ and target class 2, write the logit gradient. What happens if that row is one of four averaged examples?

**Programming.** Why is the row maximum a constant `Var`, and why do we reject target broadcasting in MSE?

**Investigation.** Add the same moderate constant to every logit in a row in the [loss example](../implementation/04-loss-functions). Predict loss and gradients, then repeat with extreme values and record where floating-point representation becomes the limit.

::: details Answers

Confidence can improve without changing the largest score. The one-row gradient is $[0.2,0.3,-0.5]$; in a four-row mean it becomes $[0.05,0.075,-0.125]$ for that row. The common shift cancels, so its derivative is unnecessary. MSE target broadcasting could silently compare the wrong positions. Common finite row shifts leave mathematical loss and gradient invariant; moderate numerical tests should agree within a declared tolerance, while extreme differences may overflow.
:::

## Completion criteria

- [ ] I can compute both losses and explain their different reductions.
- [ ] I can distinguish class scores, probabilities and decisions.
- [ ] I can derive the $p-q$ gradient and explain the constant row shift.
- [ ] I can state the remaining numeric and shape failure cases.

## Next

[Optimizers](./06-optimizers) turns these gradients into parameter updates. [Loss Functions in Rust](../implementation/04-loss-functions) implements and gradient-checks the objectives.

New terms from this lesson: [regression](/glossary/n-r#regression), [classification](/glossary/a-c#classification), [target](/glossary/s-z#target), [logit](/glossary/g-m#logit), [cross-entropy](/glossary/a-c#cross-entropy), [one-hot encoding](/glossary/n-r#one-hot-encoding), [argmax](/glossary/a-c#argmax), [accuracy](/glossary/a-c#accuracy).
