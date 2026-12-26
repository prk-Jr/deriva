//! Int8 quantization: the encoding rules, the layer layout and inference.

#[path = "../examples/support/quantize.rs"]
mod quantize;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};
use quantize::{Activations, Granularity, QuantError, QuantLinear, QuantMlp};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn rounds_half_to_even_and_saturates() {
    assert_eq!(quantize::quantize(0.375, 0.25).unwrap(), (2, false)); // 1.5 → 2
    assert_eq!(quantize::quantize(0.625, 0.25).unwrap(), (2, false)); // 2.5 → 2
    assert_eq!(quantize::quantize(-0.625, 0.25).unwrap(), (-2, false));
    assert_eq!(quantize::quantize(0.3, 0.25).unwrap(), (1, false));
    assert_eq!(quantize::quantize(31.75, 0.25).unwrap(), (127, false));
    assert_eq!(quantize::quantize(40.0, 0.25).unwrap(), (127, true));
    assert_eq!(quantize::quantize(-40.0, 0.25).unwrap(), (-127, true));
    // -128 is never produced: symmetric codes stop at -127.
    assert_eq!(quantize::quantize(-32.0, 0.25).unwrap(), (-127, true));
}

#[test]
fn rejects_non_finite_values_and_bad_scales() {
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(quantize::quantize(bad, 0.25), Err(QuantError::NotFinite));
        assert_eq!(
            quantize::symmetric_scale(&[1.0, bad]),
            Err(QuantError::NotFinite)
        );
        assert_eq!(
            quantize::symmetric_scale(&[bad, 1.0]),
            Err(QuantError::NotFinite)
        );
    }
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            quantize::quantize(1.0, scale),
            Err(QuantError::Scale(_))
        ));
    }
    // A finite value can still overflow when divided by a tiny scale.
    assert_eq!(
        quantize::quantize(1e300, 1e-300),
        Err(QuantError::NotFinite)
    );
}

#[test]
fn the_symmetric_scale_maps_the_largest_magnitude_to_127() {
    assert_eq!(
        quantize::symmetric_scale(&[0.5, -2.54, 1.0]).unwrap(),
        2.54 / 127.0
    );
    assert_eq!(quantize::symmetric_scale(&[0.0, -0.0]).unwrap(), 1.0);
    assert_eq!(quantize::symmetric_scale(&[]).unwrap(), 1.0);
    let s = quantize::symmetric_scale(&[-3.0, 2.0]).unwrap();
    assert_eq!(quantize::quantize(-3.0, s).unwrap(), (-127, false));
}

#[test]
fn per_column_scales_follow_each_output() {
    // Column 0 holds large weights, column 1 small ones.
    let w = matrix(&[2.54, 0.01, -1.27, -0.0254], &[2, 2]);
    let b = matrix(&[0.5, -0.5], &[2]);
    let tensor = QuantLinear::new(&w, &b, Granularity::PerTensor).unwrap();
    let column = QuantLinear::new(&w, &b, Granularity::PerColumn).unwrap();
    assert_eq!(tensor.scales(), [2.54 / 127.0]);
    assert_eq!(column.scales(), [2.54 / 127.0, 0.0254 / 127.0]);
    // One shared grid squeezes column 1 into the codes 0 and -1 (0.01 / 0.02
    // rounds to 0); its own grid gives it 50 and -127.
    let shared = tensor.dequantized();
    assert_eq!([shared[1], shared[3]], [0.0, -tensor.scales()[0]]);
    let own = column.dequantized();
    assert!((own[1] - 0.01).abs() < 1e-12 && (own[3] + 0.0254).abs() < 1e-12);
    assert_eq!(tensor.bytes(), 4 + 8 * (1 + 2));
    assert_eq!(column.bytes(), 4 + 8 * (2 + 2));
}

#[test]
fn reconstruction_error_is_at_most_half_a_step() {
    let mut random = Random::new(3);
    let w: Vec<f64> = (0..60).map(|_| random.uniform() * 4.0 - 2.0).collect();
    let w = matrix(&w, &[12, 5]);
    let b = Tensor::zeros(&[5]).unwrap();
    for granularity in [Granularity::PerTensor, Granularity::PerColumn] {
        let layer = QuantLinear::new(&w, &b, granularity).unwrap();
        let scales = layer.scales();
        for (index, (original, rebuilt)) in w.iter().zip(layer.dequantized()).enumerate() {
            let s = if scales.len() == 1 {
                scales[0]
            } else {
                scales[index % 5]
            };
            assert!((original - rebuilt).abs() <= s / 2.0 * (1.0 + 1e-12));
        }
    }
}

#[test]
fn rejects_bad_layouts_and_values() {
    let w = Tensor::zeros(&[2, 3]).unwrap();
    let b = Tensor::zeros(&[3]).unwrap();
    let wrong_bias = Tensor::zeros(&[2]).unwrap();
    let g = Granularity::PerTensor;
    assert_eq!(
        QuantLinear::new(&w, &wrong_bias, g).unwrap_err(),
        QuantError::Layout
    );
    assert_eq!(QuantLinear::new(&b, &b, g).unwrap_err(), QuantError::Layout);
    let nan_bias = matrix(&[0.0, f64::NAN, 0.0], &[3]);
    assert_eq!(
        QuantLinear::new(&w, &nan_bias, g).unwrap_err(),
        QuantError::NotFinite
    );
    let nan_weight = matrix(&[0.0, 0.0, 0.0, 0.0, f64::NAN, 0.0], &[2, 3]);
    let error = QuantLinear::new(&nan_weight, &b, Granularity::PerColumn).unwrap_err();
    assert_eq!(error, QuantError::NotFinite);
    assert_eq!(QuantMlp::new(&[], g).unwrap_err(), QuantError::Layout);
    assert_eq!(
        QuantMlp::new(std::slice::from_ref(&w), g).unwrap_err(),
        QuantError::Layout
    );
    // Widths 2 → 3, then a layer that expects 2 inputs: they do not chain.
    let next = Tensor::zeros(&[2, 1]).unwrap();
    let bias = Tensor::zeros(&[1]).unwrap();
    let chain = QuantMlp::new(&[w, b, next, bias], g).unwrap_err();
    assert_eq!(chain, QuantError::Layout);
}

#[test]
fn rejects_layers_too_wide_for_the_accumulator() {
    assert_eq!(quantize::MAX_INPUTS, 133_144);
    let inputs = quantize::MAX_INPUTS + 1;
    let w = Tensor::zeros(&[inputs, 1]).unwrap();
    let b = Tensor::zeros(&[1]).unwrap();
    let error = QuantLinear::new(&w, &b, Granularity::PerTensor).unwrap_err();
    assert_eq!(error, QuantError::TooWide(inputs));
    let ok = Tensor::zeros(&[quantize::MAX_INPUTS, 1]).unwrap();
    assert!(QuantLinear::new(&ok, &b, Granularity::PerTensor).is_ok());
}

fn small_model() -> (Model, Vec<Tensor>, Tensor) {
    let model = Model::new(
        &[3, 5, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(11),
    )
    .unwrap();
    let parameters = model.parameters().iter().map(Var::value).collect();
    let mut random = Random::new(12);
    let x: Vec<f64> = (0..24).map(|_| random.uniform() * 2.0 - 1.0).collect();
    (model, parameters, matrix(&x, &[8, 3]))
}

fn engine(model: &Model, x: &Tensor) -> Tensor {
    model.forward(&Var::constant(x.clone())).unwrap().value()
}

#[test]
fn quantized_logits_stay_close_to_the_f64_model() {
    let (model, parameters, x) = small_model();
    let reference = engine(&model, &x);
    for granularity in [Granularity::PerTensor, Granularity::PerColumn] {
        let mlp = QuantMlp::new(&parameters, granularity).unwrap();
        let out = mlp.logits(&x, Activations::F64).unwrap();
        assert_eq!(out.logits.shape(), [8, 2]);
        assert_eq!((out.saturated, out.largest_sum), (0, 0));
        let error = quantize::max_abs_diff(&out.logits, &reference);
        assert!(error > 0.0 && error < 0.05, "{error}");
        let int8 = mlp
            .logits(
                &x,
                Activations::Int8 {
                    input_scale: 1.0 / 127.0,
                },
            )
            .unwrap();
        let error = quantize::max_abs_diff(&int8.logits, &reference);
        assert!(error > 0.0 && error < 0.1, "{error}");
        assert!(int8.largest_sum > 0);
    }
}

#[test]
fn exactly_representable_weights_give_exact_logits() {
    // Weights on the grid 1/127 and inputs on the same grid: integer sums are
    // exact, so only the final scaling rounds.
    let w = matrix(&[127.0 / 127.0, -64.0 / 127.0, 3.0 / 127.0, 0.0], &[2, 2]);
    let b = matrix(&[0.25, -0.5], &[2]);
    let mlp = QuantMlp::new(&[w.clone(), b.clone()], Granularity::PerTensor).unwrap();
    let x = matrix(&[1.0, -1.0], &[1, 2]);
    let expected = x.matmul(&w).unwrap().try_add(&b).unwrap();
    let f64_out = mlp.logits(&x, Activations::F64).unwrap();
    assert!(quantize::max_abs_diff(&f64_out.logits, &expected) < 1e-15);
    let int_out = mlp
        .logits(
            &x,
            Activations::Int8 {
                input_scale: 1.0 / 127.0,
            },
        )
        .unwrap();
    assert!(quantize::max_abs_diff(&int_out.logits, &expected) < 1e-15);
    // Column 0: 127·127 + (-127)·3; column 1: 127·(-64).
    assert_eq!(int_out.largest_sum, 127 * 127 - 127 * 3);
    // With the signs swapped the largest sum is negative: its size counts.
    let negative = mlp.logits(
        &matrix(&[-1.0, 1.0], &[1, 2]),
        Activations::Int8 {
            input_scale: 1.0 / 127.0,
        },
    );
    assert_eq!(negative.unwrap().largest_sum, 127 * 127 - 127 * 3);
}

#[test]
fn the_input_scale_multiplies_integer_sums() {
    // Inputs on the grid 0.5: codes 2 and -1 stand for 1.0 and -0.5.
    let w = matrix(&[127.0 / 127.0, 0.0, 0.0, -127.0 / 127.0], &[2, 2]);
    let b = Tensor::zeros(&[2]).unwrap();
    let mlp = QuantMlp::new(&[w, b], Granularity::PerTensor).unwrap();
    let x = matrix(&[1.0, -0.5], &[1, 2]);
    let out = mlp
        .logits(&x, Activations::Int8 { input_scale: 0.5 })
        .unwrap();
    assert_eq!(out.logits.to_vec(), [1.0, 0.5]);
    assert_eq!(out.largest_sum, 2 * 127);
}

#[test]
fn hidden_layers_use_tanh() {
    // Two layers of identity weights: the output is tanh of the input.
    let eye = matrix(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let zero = Tensor::zeros(&[2]).unwrap();
    let mlp = QuantMlp::new(
        &[eye.clone(), zero.clone(), eye, zero],
        Granularity::PerTensor,
    )
    .unwrap();
    let x = matrix(&[0.5, -2.0], &[1, 2]);
    let out = mlp.logits(&x, Activations::F64).unwrap().logits.to_vec();
    // The second layer multiplies by 127 codes and a scale of 1/127, which
    // may change the last bit.
    assert!((out[0] - 0.5_f64.tanh()).abs() < 1e-15);
    assert!((out[1] - (-2.0_f64).tanh()).abs() < 1e-15);
}

#[test]
fn counts_saturated_inputs_only_in_the_first_layer() {
    let (_, parameters, _) = small_model();
    let mlp = QuantMlp::new(&parameters, Granularity::PerColumn).unwrap();
    let x = matrix(&[0.5, 3.0, -4.0], &[1, 3]);
    let out = mlp
        .logits(
            &x,
            Activations::Int8 {
                input_scale: 1.0 / 127.0,
            },
        )
        .unwrap();
    assert_eq!(out.saturated, 2);
}

#[test]
fn rejects_bad_inputs() {
    let (_, parameters, x) = small_model();
    let mlp = QuantMlp::new(&parameters, Granularity::PerTensor).unwrap();
    let wide = Tensor::zeros(&[2, 4]).unwrap();
    let expected = QuantError::Width {
        expected: 3,
        found: 4,
    };
    assert_eq!(mlp.logits(&wide, Activations::F64).unwrap_err(), expected);
    let vector = Tensor::zeros(&[3]).unwrap();
    assert!(matches!(
        mlp.logits(&vector, Activations::F64),
        Err(QuantError::Width { .. })
    ));
    // Rank 3 with a matching second size is still not a batch of rows.
    let cube = Tensor::zeros(&[1, 3, 1]).unwrap();
    assert!(matches!(
        mlp.logits(&cube, Activations::F64),
        Err(QuantError::Width { .. })
    ));
    let nan = matrix(&[0.0, f64::NAN, 0.0], &[1, 3]);
    assert_eq!(
        mlp.logits(&nan, Activations::F64).unwrap_err(),
        QuantError::NotFinite
    );
    let int8 = Activations::Int8 { input_scale: 1.0 };
    assert_eq!(mlp.logits(&nan, int8).unwrap_err(), QuantError::NotFinite);
    let bad_scale = Activations::Int8 { input_scale: 0.0 };
    assert_eq!(
        mlp.logits(&x, bad_scale).unwrap_err(),
        QuantError::Scale(0.0)
    );
}

#[test]
fn bytes_count_codes_scales_and_biases() {
    let (_, parameters, _) = small_model();
    let tensor = QuantMlp::new(&parameters, Granularity::PerTensor).unwrap();
    let column = QuantMlp::new(&parameters, Granularity::PerColumn).unwrap();
    // 3·5 + 5·2 = 25 codes and 7 biases; 2 or 5 + 2 scales.
    assert_eq!(tensor.bytes(), 25 + 8 * (2 + 7));
    assert_eq!(column.bytes(), 25 + 8 * (7 + 7));
    assert_eq!(tensor.layers().len(), 2);
}

#[test]
fn max_abs_diff_keeps_nan_visible() {
    let a = matrix(&[1.0, f64::NAN], &[2]);
    let b = matrix(&[0.0, 0.0], &[2]);
    assert!(quantize::max_abs_diff(&a, &b).is_nan());
    let c = matrix(&[f64::NAN, 1.0], &[2]);
    assert!(quantize::max_abs_diff(&c, &b).is_nan());
    assert_eq!(quantize::max_abs_diff(&matrix(&[1.0, -3.0], &[2]), &b), 3.0);
}

#[test]
fn errors_explain_themselves() {
    assert_eq!(
        QuantError::TooWide(9).to_string(),
        "9 inputs exceed the i32 accumulator bound"
    );
    let width = QuantError::Width {
        expected: 3,
        found: 4,
    };
    assert_eq!(width.to_string(), "expected 3 input columns, found 4");
}
