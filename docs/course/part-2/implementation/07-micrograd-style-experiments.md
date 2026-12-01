---
track: implementation
lesson: Part II · Implementation lesson 7
status: available
prerequisites:
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
  - text: "Gradient Accumulation"
    link: /course/part-2/theory/09-gradient-accumulation
companions:
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
  - text: "Gradient Accumulation"
    link: /course/part-2/theory/09-gradient-accumulation
---

# Micrograd-Style Experiments

<LessonMeta />

The engine is complete. Now use it for its purpose: differentiate a neuron, train it, and train a small network to learn something no single neuron can. The scale and spirit follow Andrej Karpathy's micrograd.

## Learning objective

Build a tiny neural network from `Value`s, train it deterministically, and verify every parameter's gradient.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Neuron, weight, bias, learning rate | [Backpropagation §2–3](/course/part-2/theory/07-backpropagation#neuron) |
| `zero_grad` and graph lifetime | [Gradient Accumulation §4–5](/course/part-2/theory/09-gradient-accumulation#zero-grad) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| $\tanh$ | [Chain Rule §4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table) |

Finish [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine) first.

## What you will build

```text
crates/deriva-autograd/
├── examples/
│   ├── micrograd_neuron.rs       ← step 1
│   ├── micrograd_mlp.rs          ← step 3
│   └── support/
│       └── mlp.rs                ← step 2
└── tests/
    └── micrograd_training.rs     ← step 4
```

```rust
// Overview only
Mlp::new(&[2, 4, 1], seed);
train_step(&network, &XOR, learning_rate);
```

No library file changes.

## Step 1 — One neuron

**Why.** It checks the hand calculation from [Backpropagation §2](/course/part-2/theory/07-backpropagation#neuron), then trains three parameters.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `&x1 * &w1 + …` | Borrowing keeps the parameters usable for the next step | [Graphs §6](/course/part-2/theory/03-computational-graphs#operators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `loss.zero_grad()` | Clears the parameters, which are leaves of this graph | [Accumulation §4](/course/part-2/theory/09-gradient-accumulation#zero-grad) |
| `set_data` | Updates leaves in place; the next step rebuilds the graph | [§6](/course/part-2/theory/09-gradient-accumulation#stale) |

*Alternative not chosen:* a `Neuron` type. For one neuron, the formula is clearer.

::: code-group

```rust [crates/deriva-autograd/examples/micrograd_neuron.rs]
//! # Example: one neuron, differentiated and trained
//!
//! **Demonstrates:** the gradients of a single tanh neuron, then 20 steps of
//! gradient descent on its three parameters.
//!
//! **Theory:** `docs/course/part-2/theory/07-backpropagation.md`,
//! `docs/course/part-2/theory/09-gradient-accumulation.md`
//!
//! **Run:** `cargo run --example micrograd_neuron`
//!
//! **Experiment:** delete the `loss.zero_grad()` line and compare the losses.

use deriva_autograd::Value;

fn main() {
    let x1 = Value::new(2.0).with_name("x1");
    let x2 = Value::new(0.0).with_name("x2");
    let w1 = Value::new(-3.0).with_name("w1");
    let w2 = Value::new(1.0).with_name("w2");
    let bias = Value::new(6.7).with_name("bias");

    let sum = &x1 * &w1 + &x2 * &w2 + &bias;
    let output = sum.tanh();
    output.backward();

    println!("sum = {:.6}, output = {:.6}", sum.data(), output.data());
    for value in [&x1, &w1, &x2, &w2, &bias] {
        println!(
            "{:<4} = {:>4}  d output / d {:<4} = {:>9.6}",
            value.name().unwrap_or_default(),
            value.data(),
            value.name().unwrap_or_default(),
            value.grad()
        );
    }

    let target = -0.5;
    println!();
    println!("training toward {target}");
    println!("step  output     loss");
    for step in 0..=20 {
        let output = (&x1 * &w1 + &x2 * &w2 + &bias).tanh();
        let loss = (&output - target).pow(2.0);
        if step % 5 == 0 {
            println!("{step:>4}  {:>9.6}  {:.6}", output.data(), loss.data());
        }
        loss.zero_grad();
        loss.backward();
        for parameter in [&w1, &w2, &bias] {
            parameter.set_data(parameter.data() - 0.1 * parameter.grad());
        }
    }
}
```

:::

```bash
cargo run --example micrograd_neuron
```

::: code-group

```text [Output of: cargo run --quiet --example micrograd_neuron]
sum = 0.700000, output = 0.604368
x1   =    2  d output / d x1   = -1.904219
w1   =   -3  d output / d w1   =  1.269479
x2   =    0  d output / d x2   =  0.634740
w2   =    1  d output / d w2   =  0.000000
bias =  6.7  d output / d bias =  0.634740

training toward -0.5
step  output     loss
   0   0.604368  1.219628
   5  -0.497342  0.000007
  10  -0.499958  0.000000
  15  -0.499999  0.000000
  20  -0.500000  0.000000
```

:::

The five gradients match the hand calculation. `w2` has gradient 0 because its input is 0. The loss printed as `0.000000` is small, not exactly zero: it is rounded to six decimals.

## Step 2 — A small network

**Why.** A **multilayer perceptron** (MLP) is layers of neurons, where each layer's outputs feed the next. "Perceptron" is the name of an early artificial neuron. `[2, 4, 1]` means 2 inputs, a *hidden* layer of 4 neurons, and 1 output neuron.

The **loss** is the **mean squared error**, the average of (output − target)². Squaring makes every error positive and punishes large ones more.

**Initial weights** must differ from one another. If all hidden neurons started identical they would receive identical gradients and stay identical forever. We need numbers that *look* random but are the same on every run. A **linear congruential generator** does it in one line of arithmetic, $s \leftarrow s \cdot m + c$, keeping 64 bits.

| Primitive | Why here |
| --- | --- |
| `wrapping_mul`, `wrapping_add` | Keep the low 64 bits; ordinary `*` would panic on overflow in debug builds |
| `self.0 >> 11` | Keeps the top 53 bits, as many as an `f64` holds exactly. The low bits of this generator are poor |
| `.windows(2)` | Pairs of neighbouring sizes: `[2, 4]`, `[4, 1]` |
| `.iter().flatten()` | Walks the neurons of all layers |
| `Vec<Value>` of parameters | Handles to the same nodes the network uses, so updates are seen by it |
| `&self` everywhere | Parameters change through interior mutability ([Graphs §4](/course/part-2/theory/03-computational-graphs#interior-mutability)) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternatives not chosen:*

- **The `rand` crate:** better randomness, but a dependency, and a generator's output may change between versions. Ours is not for statistics or security.
- **Putting `Mlp` in the library:** neural networks are Part IV's subject. Cargo ignores `examples/support/` as an example because it has no `main.rs`, so the file can be shared by the example and the tests through `#[path]`.
- **ReLU:** works too, but $\tanh$ is smooth, so gradient checks are valid everywhere.

::: code-group

```rust [crates/deriva-autograd/examples/support/mlp.rs]
//! A small neural network built only from `Value`s.
//!
//! Shared by the `micrograd_mlp` example and the training tests. It lives
//! outside the library because neural networks are Part IV's subject.

use deriva_autograd::Value;

/// A tiny deterministic generator (a linear congruential generator).
pub struct Random(u64);

impl Random {
    /// Starts a sequence. The same seed always gives the same sequence.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next number, at least -1 and less than 1.
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top_53_bits = (self.0 >> 11) as f64;
        top_53_bits / (1_u64 << 52) as f64 - 1.0
    }
}

/// One neuron: a weight per input, and a bias.
struct Neuron {
    weights: Vec<Value>,
    bias: Value,
}

impl Neuron {
    fn new(inputs: usize, random: &mut Random) -> Self {
        Self {
            weights: (0..inputs).map(|_| Value::new(random.next())).collect(),
            bias: Value::new(0.0),
        }
    }

    fn forward(&self, inputs: &[Value]) -> Value {
        let mut sum = self.bias.clone();
        for (weight, input) in self.weights.iter().zip(inputs) {
            sum = sum + weight * input;
        }
        sum.tanh()
    }
}

/// A multilayer perceptron: layers of tanh neurons, each fed by the previous.
pub struct Mlp {
    layers: Vec<Vec<Neuron>>,
}

impl Mlp {
    /// Builds a network. `sizes` lists the inputs, then the neurons per layer.
    pub fn new(sizes: &[usize], seed: u64) -> Self {
        let mut random = Random::new(seed);
        let layers = sizes
            .windows(2)
            .map(|pair| {
                (0..pair[1])
                    .map(|_| Neuron::new(pair[0], &mut random))
                    .collect()
            })
            .collect();
        Self { layers }
    }

    /// Handles to every weight and bias.
    pub fn parameters(&self) -> Vec<Value> {
        let mut parameters = Vec::new();
        for neuron in self.layers.iter().flatten() {
            parameters.extend(neuron.weights.iter().cloned());
            parameters.push(neuron.bias.clone());
        }
        parameters
    }

    /// Runs the network and returns its single output.
    pub fn forward(&self, inputs: &[f64]) -> Value {
        let mut signals: Vec<Value> = inputs.iter().map(|&x| Value::new(x)).collect();
        for layer in &self.layers {
            signals = layer
                .iter()
                .map(|neuron| neuron.forward(&signals))
                .collect();
        }
        signals.remove(0)
    }

    /// The mean squared error over a dataset.
    pub fn loss(&self, data: &[([f64; 2], f64)]) -> Value {
        let mut total = Value::new(0.0);
        for (inputs, target) in data {
            total = total + (self.forward(inputs) - *target).pow(2.0);
        }
        total / data.len() as f64
    }
}

/// One step of gradient descent. Returns the loss before the step.
pub fn train_step(mlp: &Mlp, data: &[([f64; 2], f64)], learning_rate: f64) -> f64 {
    let loss = mlp.loss(data);
    loss.zero_grad();
    loss.backward();
    for parameter in mlp.parameters() {
        parameter.set_data(parameter.data() - learning_rate * parameter.grad());
    }
    loss.data()
}

/// XOR: the target is 1 when exactly one input is positive, otherwise -1.
pub const XOR: [([f64; 2], f64); 4] = [
    ([-1.0, -1.0], -1.0),
    ([-1.0, 1.0], 1.0),
    ([1.0, -1.0], 1.0),
    ([1.0, 1.0], -1.0),
];
```

:::

## Step 3 — Learn XOR

**Why.** **XOR** (exclusive or) is true when exactly one input is. No single neuron can represent it: a neuron separates the plane with one straight line, and no line has both "true" corners on one side and both "false" corners on the other.

| Primitive | Why here |
| --- | --- |
| `#[path = "support/mlp.rs"] mod mlp;` | Loads a module from a chosen file |
| `{:.6}` | Six decimals, so tiny differences between platforms' `tanh` do not show |

*Alternative not chosen:* a larger dataset. Four points show the whole process, and you can inspect every one.

::: code-group

```rust [crates/deriva-autograd/examples/micrograd_mlp.rs]
//! # Example: training a tiny network on XOR
//!
//! **Demonstrates:** forward pass, backward pass and parameter update, repeated
//! until a 2-4-1 network of tanh neurons has learned a function that no single
//! neuron can represent.
//!
//! **Theory:** `docs/course/part-2/theory/09-gradient-accumulation.md`
//!
//! **Run:** `cargo run --example micrograd_mlp`
//!
//! **Experiment:** change the learning rate, the seed or the number of hidden
//! neurons.

#[path = "support/mlp.rs"]
mod mlp;

use deriva_autograd::graph::reachable;
use mlp::{Mlp, XOR, train_step};

fn main() {
    let network = Mlp::new(&[2, 4, 1], 7);
    println!("parameters = {}", network.parameters().len());
    println!(
        "nodes in one loss graph = {}",
        reachable(&network.loss(&XOR)).len()
    );

    println!();
    println!("step  loss");
    for step in 0..200 {
        let loss = train_step(&network, &XOR, 0.5);
        if step % 25 == 0 {
            println!("{step:>4}  {loss:.6}");
        }
    }
    println!(" 200  {:.6}", network.loss(&XOR).data());

    println!();
    for (inputs, target) in &XOR {
        println!(
            "{inputs:?} -> {:>9.6}  (target {target})",
            network.forward(inputs).data()
        );
    }
}
```

:::

```bash
cargo run --example micrograd_mlp
```

::: code-group

```text [Output of: cargo run --quiet --example micrograd_mlp]
parameters = 17
nodes in one loss graph = 160

step  loss
   0  1.319315
  25  0.031901
  50  0.010545
  75  0.006112
 100  0.004260
 125  0.003253
 150  0.002625
 175  0.002196
 200  0.001886

[-1.0, -1.0] -> -0.948065  (target -1)
[-1.0, 1.0] ->  0.952163  (target 1)
[1.0, -1.0] ->  0.954605  (target 1)
[1.0, 1.0] -> -0.977729  (target -1)
```

:::

There are 17 parameters: four hidden neurons with 2 weights and a bias (12), and one output neuron with 4 weights and a bias (5). All four outputs have the right sign and are close to their targets.

## Step 4 — End-to-end tests

**Why.** They check the claims this page makes: correct gradients, learning, determinism, and freed memory.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `#[path = "../examples/support/mlp.rs"]` | Tests the same network the example uses | Step 2 |
| `central_difference` on each parameter | Checks all 17 gradients | [Three Methods §6](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |
| `handle_count` | Shows old graphs are freed | [Accumulation §5](/course/part-2/theory/09-gradient-accumulation#lifecycle) |

*Alternative not chosen:* asserting exact losses. They depend on the platform's `tanh`.

::: code-group

```rust [crates/deriva-autograd/tests/micrograd_training.rs]
//! End-to-end checks: a network's gradients, and a network that learns.
//!
//! Course: docs/course/part-2/implementation/07-micrograd-style-experiments.md

#[path = "../examples/support/mlp.rs"]
mod mlp;

use deriva_core::central_difference;
use mlp::{Mlp, XOR, train_step};

#[test]
fn every_parameter_gradient_matches_a_finite_difference() {
    let network = Mlp::new(&[2, 4, 1], 7);
    network.loss(&XOR).backward();

    for (index, parameter) in network.parameters().iter().enumerate() {
        let original = parameter.data();
        let loss_at = |x: f64| {
            parameter.set_data(x);
            network.loss(&XOR).data()
        };
        let numerical = central_difference(loss_at, original, 1e-5).unwrap();
        parameter.set_data(original);
        let automatic = parameter.grad();
        assert!(
            (automatic - numerical).abs() < 1e-8,
            "parameter {index}: automatic {automatic}, numerical {numerical}"
        );
    }
}

#[test]
fn the_network_learns_xor() {
    let network = Mlp::new(&[2, 4, 1], 7);
    let before = network.loss(&XOR).data();
    for _ in 0..200 {
        train_step(&network, &XOR, 0.5);
    }
    let after = network.loss(&XOR).data();
    assert!(after < before / 10.0, "loss went from {before} to {after}");
    for (inputs, target) in &XOR {
        let output = network.forward(inputs).data();
        assert_eq!(output.signum(), *target, "wrong sign for {inputs:?}");
    }
}

#[test]
fn training_is_deterministic() {
    let run = || {
        let network = Mlp::new(&[2, 4, 1], 7);
        (0..20)
            .map(|_| train_step(&network, &XOR, 0.5))
            .collect::<Vec<f64>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn old_graphs_are_freed_and_parameters_survive() {
    let network = Mlp::new(&[2, 4, 1], 7);
    let parameter = network.parameters().remove(0);
    let before = parameter.handle_count();
    train_step(&network, &XOR, 0.5);
    assert_eq!(parameter.handle_count(), before);
}
```

:::

```bash
cargo test -p deriva-autograd
```

64 tests pass: 50 unit, 9 gradient checks, 4 training tests and 1 doc test.

## Experiments

1. Temporarily remove `loss.zero_grad()` from the neuron and from the shared `train_step`. Predict both, then follow [Experiment 6](/course/part-2/practice/experiments#experiment-6), including restoring both files.
2. Use one hidden neuron. Can it learn XOR?
3. Try learning rates from 0.01 to 5.
4. Give every weight the same starting value. What happens?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| Loss never changes | Parameters updated before `backward`, or handles to different nodes | Clear, backward, update; share handles |
| Output stuck near $-1$ or $1$ | $\tanh$ saturated, gradient near 0 | Smaller learning rate; check `zero_grad` |
| Panic: `only an input's data can be replaced` | Updating a computed node | Update leaves only |
| Loss about 1 and stuck | An unlucky seed or too few neurons | Change the seed or the size |
| Memory grows every step | Storing loss handles | Store `loss.data()` |

## Completion criteria

- [ ] All 64 tests pass and both outputs match.
- [ ] I can explain why the weights must start different.
- [ ] I can say when each node of a step is freed.

## Next

Practise with [Autograd Exercises](/course/part-2/practice/exercises) and [Gradient Checking Experiments](/course/part-2/practice/experiments), then take the [Part II Checkpoint](/course/part-2/practice/checkpoint). Part III moves from single numbers to tensors.
