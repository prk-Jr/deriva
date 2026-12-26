//! The convolution layer against a direct loop, finite differences and its
//! own error checks.

mod support;

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use deriva_vision::{Conv2d, Window};
use support::{check_gradients, mixed, weighted_sum};

/// Cross-correlation written out with loops, independently of the layer.
/// `x` is `[batch, c, h, w]`, `weight` is `[c·k·k, f]` and the result is
/// `[batch, f, oh, ow]`, all flattened.
fn direct(
    x: &[f64],
    batch: usize,
    c: usize,
    window: &Window,
    weight: &[f64],
    bias: &[f64],
) -> Vec<f64> {
    let (h, w, k) = (window.height(), window.width(), window.size());
    let (oh, ow, f) = (window.output_height(), window.output_width(), bias.len());
    let mut out = Vec::new();
    for b in 0..batch {
        for filter in 0..f {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = bias[filter];
                    for channel in 0..c {
                        for dy in 0..k {
                            for dx in 0..k {
                                let y =
                                    (oy * window.step() + dy) as isize - window.padding() as isize;
                                let xx =
                                    (ox * window.step() + dx) as isize - window.padding() as isize;
                                if y < 0 || xx < 0 || y >= h as isize || xx >= w as isize {
                                    continue;
                                }
                                let pixel =
                                    x[((b * c + channel) * h + y as usize) * w + xx as usize];
                                let row = (channel * k + dy) * k + dx;
                                sum += pixel * weight[row * f + filter];
                            }
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    out
}

/// (height, width, size, step, padding, channels, filters)
const CASES: [(usize, usize, usize, usize, usize, usize, usize); 4] = [
    (4, 4, 2, 1, 0, 1, 1),
    (5, 6, 3, 2, 1, 2, 3),
    (7, 5, 3, 1, 1, 3, 2),
    (6, 4, 2, 2, 0, 2, 4),
];

#[test]
fn outputs_match_a_direct_loop() {
    for (h, w, k, s, p, c, f) in CASES {
        let window = Window::new(h, w, k, s, p).unwrap();
        let weight = mixed(&[c * k * k, f]);
        let bias = Tensor::arange(f).mul_scalar(0.25);
        let layer = Conv2d::from_tensors(window, weight.clone(), bias.clone()).unwrap();
        let x = mixed(&[2, c * h * w]).add_scalar(0.1);
        let y = layer.forward(&Var::constant(x.clone())).unwrap();
        assert_eq!(y.shape(), [2, layer.output_width()]);
        let expected = direct(&x.to_vec(), 2, c, &window, &weight.to_vec(), &bias.to_vec());
        for (a, b) in y.value().to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "case {h}x{w} k{k}: {a} vs {b}");
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    let window = Window::new(4, 5, 3, 2, 1).unwrap();
    let layer = Conv2d::from_tensors(window, mixed(&[2 * 9, 3]), mixed(&[3])).unwrap();
    let x = Var::new(mixed(&[2, 2 * 4 * 5]));
    let variables = [x.clone(), layer.weight().clone(), layer.bias().clone()];
    check_gradients("conv2d", &variables, || weighted_sum(&layer.forward(&x)?));
}

#[test]
fn a_single_bright_pixel_shows_the_filter_flipped() {
    // Cross-correlation slides the filter without flipping it, so an impulse
    // comes out as the filter rotated by 180 degrees.
    let window = Window::new(3, 3, 3, 1, 1).unwrap();
    let filter = Tensor::from_vec((1..=9).map(f64::from).collect(), &[9, 1]).unwrap();
    let layer = Conv2d::from_tensors(window, filter, Tensor::zeros(&[1]).unwrap()).unwrap();
    let mut impulse = vec![0.0; 9];
    impulse[4] = 1.0;
    let x = Var::constant(Tensor::from_vec(impulse, &[1, 9]).unwrap());
    let y = layer.forward(&x).unwrap().value().to_vec();
    assert_eq!(y, [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
}

#[test]
fn every_position_shares_the_same_filter() {
    // A filter that picks the window's centre copies the image; its bias is
    // added at every position.
    let window = Window::new(3, 4, 3, 1, 1).unwrap();
    let mut centre = vec![0.0; 9];
    centre[4] = 1.0;
    let weight = Tensor::from_vec(centre, &[9, 1]).unwrap();
    let layer = Conv2d::from_tensors(window, weight, Tensor::vector(&[0.5])).unwrap();
    let x = mixed(&[1, 12]);
    let y = layer.forward(&Var::constant(x.clone())).unwrap();
    assert_eq!(y.value().to_vec(), x.add_scalar(0.5).to_vec());
    assert_eq!(layer.parameter_count(), 10);
}

#[test]
fn a_new_layer_is_reproducible_and_describes_itself() {
    let make = |seed| {
        let window = Window::new(8, 8, 3, 1, 1).unwrap();
        Conv2d::new(window, 2, 4, Init::He, &mut Random::new(seed)).unwrap()
    };
    let (a, b, c) = (make(3), make(3), make(4));
    assert_eq!(a.weight().value(), b.weight().value());
    assert_ne!(a.weight().value(), c.weight().value());
    assert_eq!(a.weight().shape(), [18, 4]);
    assert_eq!(a.bias().value().to_vec(), [0.0; 4]);
    assert_eq!((a.input_width(), a.output_width()), (128, 256));
    assert_eq!(a.parameter_count(), 18 * 4 + 4);
    assert_eq!(
        a.describe(),
        "Conv2d 2x8x8 -> 4x8x8 (3x3, step 1, padding 1)"
    );
}

#[test]
fn wrong_shapes_are_reported() {
    let window = Window::new(4, 4, 3, 1, 0).unwrap();
    let rank = Conv2d::from_tensors(window, Tensor::arange(9), Tensor::vector(&[0.0]));
    let expected = NnError::Tensor(TensorError::RankMismatch {
        expected: 2,
        actual: 1,
    });
    assert_eq!(rank.err(), Some(expected));
    let rows = Conv2d::from_tensors(window, mixed(&[10, 2]), mixed(&[2]));
    let expected = NnError::Shape {
        op: "conv2d weight",
        expected: vec![9, 2],
        actual: vec![10, 2],
    };
    assert_eq!(rows.err(), Some(expected));
    for shape in [&[1][..], &[1, 2]] {
        let bias = Conv2d::from_tensors(window, mixed(&[9, 2]), mixed(shape));
        assert!(matches!(
            bias,
            Err(NnError::Shape {
                op: "conv2d bias",
                ..
            })
        ));
    }
    let none = Conv2d::from_tensors(window, Tensor::zeros(&[9, 0]).unwrap(), mixed(&[0]));
    assert_eq!(none.err(), Some(NnError::Zero { what: "filters" }));
    let no_channels = Conv2d::new(window, 0, 2, Init::He, &mut Random::new(1));
    assert_eq!(no_channels.err(), Some(NnError::Zero { what: "channels" }));

    let layer = Conv2d::from_tensors(window, mixed(&[18, 2]), mixed(&[2])).unwrap();
    // 16 numbers would be one channel; this layer expects two (32 numbers).
    let width = layer.forward(&Var::constant(mixed(&[2, 16])));
    let expected = NnError::Shape {
        op: "conv2d input",
        expected: vec![2, 32],
        actual: vec![2, 16],
    };
    assert_eq!(width.err(), Some(expected));
    assert!(layer.forward(&Var::constant(mixed(&[64]))).is_err());
}

#[test]
fn a_nan_pixel_spoils_its_own_image_but_not_the_others() {
    // 0 × NaN is NaN, so the dense selection spreads one NaN pixel to every
    // patch of its image, even patches that do not contain it.
    let window = Window::new(4, 4, 2, 2, 0).unwrap();
    let layer = Conv2d::from_tensors(window, mixed(&[4, 2]), mixed(&[2])).unwrap();
    let mut values = mixed(&[2, 16]).to_vec();
    values[0] = f64::NAN;
    let x = Var::new(Tensor::from_vec(values, &[2, 16]).unwrap());
    let y = layer.forward(&x).unwrap();
    let values = y.value().to_vec();
    let (first, second) = values.split_at(8);
    assert!(first.iter().all(|v| v.is_nan()), "{first:?}");
    assert!(second.iter().all(|v| v.is_finite()), "{second:?}");
    y.sum().backward().unwrap();
    assert!(layer.weight().grad().unwrap().iter().all(f64::is_nan));
    assert!(layer.bias().grad().unwrap().iter().all(f64::is_finite));
}
