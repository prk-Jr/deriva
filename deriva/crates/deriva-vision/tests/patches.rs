//! The selection matrix takes the same patches as a loop, and its transpose
//! adds patch values back onto the pixels they came from.

mod support;

use deriva_tensor::{Tensor, Var};
use deriva_vision::{Window, extract_patches, selection_matrix};
use support::{check_gradients, mixed, weighted_sum};

/// Windows with unequal sides, steps that leave a remainder, and padding.
fn windows() -> Vec<Window> {
    [
        (4, 4, 3, 1, 0),
        (5, 6, 3, 2, 1),
        (7, 5, 2, 2, 0),
        (3, 4, 3, 1, 2),
        (6, 6, 1, 3, 0),
    ]
    .iter()
    .map(|&(h, w, k, s, p)| Window::new(h, w, k, s, p).unwrap())
    .collect()
}

/// Adds every patch value back onto its source pixel, with plain loops.
fn scatter(patches: &[f64], window: &Window) -> Vec<f64> {
    let mut image = vec![0.0; window.pixels()];
    let k = window.size();
    for oy in 0..window.output_height() {
        for ox in 0..window.output_width() {
            for dy in 0..k {
                for dx in 0..k {
                    let y = (oy * window.step() + dy) as isize - window.padding() as isize;
                    let x = (ox * window.step() + dx) as isize - window.padding() as isize;
                    let inside = (0..window.height() as isize).contains(&y)
                        && (0..window.width() as isize).contains(&x);
                    if inside {
                        let column = (oy * window.output_width() + ox) * k * k + dy * k + dx;
                        image[y as usize * window.width() + x as usize] += patches[column];
                    }
                }
            }
        }
    }
    image
}

#[test]
fn multiplying_by_the_selection_takes_the_patches() {
    for window in windows() {
        let image = mixed(&[1, window.pixels()]);
        let s = selection_matrix(&window).unwrap();
        let by_matrix = image.matmul(&s).unwrap().to_vec();
        let by_loop = extract_patches(&image.to_vec(), &window).unwrap();
        assert_eq!(by_matrix, by_loop, "{window:?}");
    }
}

#[test]
fn the_transpose_adds_patches_back_onto_their_pixels() {
    for window in windows() {
        let s = selection_matrix(&window).unwrap();
        let patches = mixed(&[1, s.shape()[1]]);
        let back = patches.matmul(&s.transpose(0, 1).unwrap()).unwrap();
        let expected = scatter(&patches.to_vec(), &window);
        for (a, b) in back.to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "{window:?}: {a} vs {b}");
        }
    }
}

#[test]
fn ones_sent_back_count_the_windows_covering_each_pixel() {
    let window = Window::new(4, 4, 3, 1, 0).unwrap();
    let s = selection_matrix(&window).unwrap();
    let ones = Tensor::ones(&[1, s.shape()[1]]).unwrap();
    let counts = ones.matmul(&s.transpose(0, 1).unwrap()).unwrap();
    let expected = [
        1.0, 2.0, 2.0, 1.0, 2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0, 2.0, 1.0, 2.0, 2.0, 1.0,
    ];
    assert_eq!(counts.to_vec(), expected);
}

#[test]
fn autograd_sends_gradients_back_through_the_transpose() {
    for window in windows() {
        let s = Var::constant(selection_matrix(&window).unwrap());
        let image = Var::new(mixed(&[1, window.pixels()]));
        let patches = image.matmul(&s).unwrap();
        let weights = mixed(&patches.shape());
        let loss = patches
            .try_mul(&Var::constant(weights.clone()))
            .unwrap()
            .sum();
        loss.backward().unwrap();
        let expected = scatter(&weights.to_vec(), &window);
        for (a, b) in image.grad().unwrap().to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "{window:?}: {a} vs {b}");
        }
    }
}

#[test]
fn gradients_through_the_selection_match_finite_differences() {
    let window = Window::new(5, 6, 3, 2, 1).unwrap();
    let s = Var::constant(selection_matrix(&window).unwrap());
    let image = Var::new(mixed(&[2, window.pixels()]));
    let variables = [image.clone()];
    check_gradients("selection", &variables, || weighted_sum(&image.matmul(&s)?));
}
