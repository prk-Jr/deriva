---
track: theory
lesson: Part IV · Theory lesson 2
status: available
prerequisites:
  - text: What Is a Neuron?
    link: /course/part-4/theory/01-what-is-a-neuron
companions:
  - text: Linear Layer
    link: /course/part-4/implementation/01-linear-layer
---

# Weights and Biases

<LessonMeta />

A model can contain thousands of numbers, but the distinction is simple: each example brings new features; the same weights and biases process every example. Training adjusts these shared parameters using the combined evidence of a batch.

## Learning objectives

- Read the shapes of a dense layer's inputs, weights, biases and outputs.
- Distinguish parameters, hyperparameters, values and gradient buffers.
- Derive the batch gradient of a bias and count a layer's parameters.
- Explain why a cloned parameter handle must refer to the same leaf.

## 1. Parameters persist between examples {#parameters}

A **parameter** is a model value selected by learning. For our dense layers, parameters are the weights and biases. A **hyperparameter**, such as learning rate or hidden width, is a setting chosen outside the gradient update. A seed is another experimental setting; the gradient does not select it.

We will write $\theta$ ("theta") to mean all model parameters collectively. Earlier lessons used this letter for an angle; symbols get their meaning from context. Here $L(\theta)$ means "the loss when the model uses these parameters", with the current training batch held fixed.

Parameters exist before an individual forward pass and survive after its temporary graph is dropped. A gradient buffer stores the derivative of the loss with respect to one parameter tensor. It has that tensor's shape, not the output's shape.

## 2. Fix the shape convention {#shapes}

Let $B$ be batch size, $I$ the number of input features and $O$ the number of output units. Every example occupies a row. We use

$$X\in\mathbb{R}^{B\times I},\qquad W\in\mathbb{R}^{I\times O},\qquad b\in\mathbb{R}^{O},\qquad Z=XW+b.$$

$X$ is the input matrix, $W$ the weight matrix, $b$ the bias vector and $Z$ the pre-activation matrix of shape $[B,O]$. The notation $\mathbb{R}^{B\times I}$ says "a table of real numbers with $B$ rows and $I$ columns". $W_{ij}$ is the weight from input feature $i$ to output unit $j$.

The bias broadcasts across rows. This is sharing one vector, not creating a new trainable bias per example. In element notation, with row $r$ and output $j$,

$$Z_{rj}=\sum_{i=1}^{I}X_{ri}W_{ij}+b_j.$$

Libraries can choose the other orientation. For example, [PyTorch 2.15’s linear layer](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) stores weights with shape $[O,I]$ and applies the transpose on the right. Check the declared operation and weight shape.

## 3. A batch by hand {#worked-batch}

Take

$$X=\begin{bmatrix}1&2\\3&4\end{bmatrix},\qquad
W=\begin{bmatrix}2\\-1\end{bmatrix},\qquad b=[0.5].$$

The first row gives $1(2)+2(-1)+0.5=0.5$. The second gives $3(2)+4(-1)+0.5=2.5$. Thus $Z=[[0.5],[2.5]]$ has shape $[2,1]$.

There are $IO+O$ adjustable scalar numbers. This layer has $2(1)+1=3$ parameters, regardless of batch size. A $[2,8]$ matrix plus $[8]$ bias has 24 numbers; a batch of 1000 examples still uses those same 24.

## 4. Shared use means summed gradients {#batch-gradients}

Let $G_{rj}=\partial L/\partial Z_{rj}$ be the upstream gradient for each output. The chain rule gives

$$\frac{\partial L}{\partial W}=X^\top G,\qquad
\frac{\partial L}{\partial b_j}=\sum_{r=1}^{B}G_{rj},\qquad
\frac{\partial L}{\partial X}=GW^\top.$$

$X^\top$ exchanges rows and columns. These are the matrix multiplication and broadcast rules from [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation). The bias gradient sums because each row uses the same $b_j$.

For the batch above, suppose $L$ is the sum of both outputs. Then $G=[[1],[1]]$, the weight gradient is $[[4],[6]]$ and the bias gradient is $[2]$. A mean of both outputs instead seeds $G=[[0.5],[0.5]]$, yielding $[[2],[3]]$ and $[1]$.

Do not divide by batch size in every layer. A mean loss already inserts its division into the graph. Dividing again would shrink the update twice.

## 5. Handles, snapshots and updates {#parameter-handles}

Part III's `Var` clone makes another handle to the same `Rc` graph node. That is exactly what a layer and its optimizer need: both must refer to the same parameter leaf. Constructing a fresh `Var::new` from a parameter's value would create a different leaf; updating it would leave the model unchanged.

`Var::value()` returns an immutable tensor snapshot. A clone of that tensor shares storage without allowing mutation through an alias. `set_value` replaces a leaf's value while preserving its identity and checking shape. The optimizer uses plain tensor arithmetic for updates: we do not want to differentiate through every past training step.

The forward graph retains values needed for its backward rules. After a parameter update, compute a **new forward pass** for the next batch. An old loss graph is a record of an old computation, not a recipe automatically reevaluated at new parameters. Clear gradients before each independent update.

## Key ideas {#key-ideas}

- Parameters, here the weights and biases, are selected by learning and persist between examples and forward passes. Hyperparameters, such as learning rate or hidden width, are chosen outside the gradient update.
- The shape convention is $X\in\mathbb{R}^{B\times I}$, $W\in\mathbb{R}^{I\times O}$, $b\in\mathbb{R}^{O}$ and $Z=XW+b$. Every example occupies a row, and the one bias vector broadcasts across rows.
- A dense layer has $IO+O$ parameters, regardless of batch size.
- Every row uses the same parameters, so their gradients combine the whole batch: $\frac{\partial L}{\partial W}=X^\top G$, and the bias gradient sums $G$ over the rows. A gradient buffer has its parameter's shape.
- A mean loss already divides by batch size, so layers must not divide again.
- A cloned `Var` is another handle to the same parameter leaf, so the layer and its optimizer update the same value; `set_value` replaces a leaf's value while preserving its identity. After an update, compute a new forward pass for the next batch, and clear gradients before each independent update.

## Common misconceptions

- **Batch size changes parameter count.** It changes activation storage and how many terms contribute, not the shape of $W$ or $b$.
- **Every repeated use should overwrite its gradient.** Shared uses contribute sums.
- **A bias is always unnecessary if inputs are normalized.** Normalization centers inputs; it does not guarantee the desired output is zero at that center.
- **Cloning a tensor value and cloning a parameter handle are the same.** The former shares immutable numbers; the latter shares the trainable leaf's identity.

## Knowledge check

**Conceptual.** Why is the learning rate a hyperparameter rather than a model parameter here?

**Mathematical.** How many adjustable numbers are in a layer with 3 inputs and 4 outputs? What is the output shape for 5 examples?

**Programming.** What goes wrong if `parameters()` constructs new leaves from stored tensor values?

**Investigation.** Compare summing and averaging two identical examples. Predict the bias gradient in each case, then check the linear-layer example in the [implementation](../implementation/01-linear-layer).

::: details Answers

The learning rate is configured by the experimenter rather than updated through this loss graph. The layer has $3(4)+4=16$ numbers and output shape $[5,4]$. Fresh leaves disconnect optimizer updates from the actual layer. With upstream per-example derivative $g$, a sum gives $2g$; a mean gives $g$, because its factor of one half is already in the graph.
:::

## Completion criteria

- [ ] I can predict all dense-layer shapes before running code.
- [ ] I can derive the bias sum and count parameters.
- [ ] I can explain how layer and optimizer share parameter identity.
- [ ] I know why the next batch needs a new graph.

## Next

[Activation Functions](./03-activation-functions) explains nonlinearities and their gradients. [Linear Layer](../implementation/01-linear-layer) implements the shape convention and parameter handles.

New terms from this lesson: [parameter](/glossary/n-r#parameter), [hyperparameter](/glossary/g-m#hyperparameter), [bias](/glossary/a-c#bias), [weight](/glossary/s-z#weight).
