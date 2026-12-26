//! Moving the input moves a convolution's output (equivariance); averaging
//! over all positions then forgets where things were (invariance). Both hold
//! exactly only while nothing reaches the border.

use deriva_nn::{Activation, Init, Layer, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Conv2d, Window};

/// An 8×8 image that is 0 except for a 3×3 blob with its corner at `(top, left)`.
fn blob(top: usize, left: usize) -> Var {
    let mut pixels = vec![0.0; 64];
    for (i, value) in [0.3, -1.2, 0.7, 2.0, 0.1, -0.4, 1.1, 0.9, -0.8]
        .iter()
        .enumerate()
    {
        pixels[(top + i / 3) * 8 + left + i % 3] = *value;
    }
    Var::constant(Tensor::from_vec(pixels, &[1, 64]).unwrap())
}

fn conv(filters: usize, seed: u64) -> Conv2d {
    let window = Window::new(8, 8, 3, 1, 1).unwrap();
    Conv2d::new(window, 1, filters, Init::He, &mut Random::new(seed)).unwrap()
}

#[test]
fn shifting_the_image_shifts_every_feature_map() {
    let layer = conv(2, 5);
    let before = layer.forward(&blob(2, 1)).unwrap().value();
    let after = layer.forward(&blob(3, 3)).unwrap().value(); // 1 down, 2 right
    for f in 0..2 {
        for y in 1..8 {
            for x in 2..8 {
                let moved = after.get(&[0, f * 64 + y * 8 + x]).unwrap();
                let original = before.get(&[0, f * 64 + (y - 1) * 8 + x - 2]).unwrap();
                assert_eq!(moved, original, "filter {f} at ({y}, {x})");
            }
        }
    }
}

#[test]
fn a_one_pixel_shift_is_not_seen_through_a_step_of_two() {
    // With a step of 2 the windows sample every other position, so a shift
    // by one pixel does not simply move the output.
    let window = Window::new(8, 8, 3, 2, 1).unwrap();
    let layer = Conv2d::new(window, 1, 1, Init::He, &mut Random::new(5)).unwrap();
    let before = layer.forward(&blob(2, 2)).unwrap().value().to_vec();
    let after = layer.forward(&blob(2, 3)).unwrap().value().to_vec();
    let mut moved = before.clone();
    for y in 0..4 {
        moved.copy_within(y * 4..y * 4 + 3, y * 4 + 1);
    }
    assert_ne!(after, moved);
    assert_ne!(after, before);
}

#[test]
fn global_averaging_forgets_the_position() {
    let model = Sequential::new(vec![
        Box::new(conv(4, 9)),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::global(8, 8, 4).unwrap()),
    ]);
    let here = model.forward(&blob(1, 1)).unwrap().value().to_vec();
    let there = model.forward(&blob(4, 4)).unwrap().value().to_vec();
    for (a, b) in here.iter().zip(&there) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    // At the border the padding cuts the blob's windows short.
    let edge = model.forward(&blob(0, 5)).unwrap().value().to_vec();
    assert!(here.iter().zip(&edge).any(|(a, b)| (a - b).abs() > 1e-3));
}
