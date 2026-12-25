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
