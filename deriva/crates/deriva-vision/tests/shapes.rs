//! The synthetic shape images: classes, positions, noise and errors.

use deriva_nn::{NnError, Random};
use deriva_vision::shapes::{SIDE, Shape, draw, render, shape_images};

#[test]
fn every_shape_has_five_pixels_of_ink() {
    for shape in Shape::ALL {
        let ink: usize = shape.pattern().iter().map(|r| r.matches('#').count()).sum();
        assert_eq!(ink, 5, "{shape:?}");
    }
}

#[test]
fn the_four_patterns_differ() {
    for (i, a) in Shape::ALL.iter().enumerate() {
        for b in &Shape::ALL[i + 1..] {
            assert_ne!(a.pattern(), b.pattern(), "{a:?} and {b:?}");
        }
    }
}

#[test]
fn without_noise_a_shape_is_drawn_exactly_where_asked() {
    let pixels = draw(Shape::Ell, 5, 4, 0.0, &mut Random::new(1)).unwrap();
    let expected = "........\n\
                    ........\n\
                    ........\n\
                    ........\n\
                    ........\n\
                    ....#...\n\
                    ....#...\n\
                    ....###.";
    assert_eq!(render(&pixels, SIDE), expected);
    assert_eq!(pixels.iter().sum::<f64>(), 5.0);
}

#[test]
fn shapes_stay_inside_the_allowed_columns() {
    let data = shape_images(30, 3..=5, 0.0, &mut Random::new(2)).unwrap();
    assert_eq!(
        (data.examples(), data.width(), data.classes()),
        (120, 64, 4)
    );
    let mut lefts = std::collections::BTreeSet::new();
    for image in data.features().to_vec().chunks(64) {
        let columns: Vec<usize> = (0..64).filter(|&i| image[i] > 0.0).map(|i| i % 8).collect();
        let left = *columns.iter().min().unwrap();
        assert!(columns.iter().all(|&c| c >= 3));
        lefts.insert(left);
    }
    // Every allowed left column was used, and only those.
    assert_eq!(lefts.into_iter().collect::<Vec<_>>(), [3, 4, 5]);
    // Every row where a shape fits was used as its top row.
    let tops: std::collections::BTreeSet<usize> = data
        .features()
        .to_vec()
        .chunks(64)
        .map(|image| (0..64).find(|&i| image[i] > 0.0).unwrap() / 8)
        .collect();
    assert_eq!(tops.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
}

#[test]
fn classes_come_in_order_with_equal_counts() {
    let data = shape_images(5, 0..=2, 0.25, &mut Random::new(3)).unwrap();
    assert_eq!(
        data.labels(),
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    );
}

#[test]
fn the_same_seed_gives_the_same_images() {
    let make = |seed| shape_images(4, 0..=5, 0.3, &mut Random::new(seed)).unwrap();
    assert_eq!(make(4), make(4));
    assert_ne!(make(4), make(5));
}

#[test]
fn noise_has_roughly_the_requested_spread() {
    let clean = shape_images(50, 0..=2, 0.0, &mut Random::new(6)).unwrap();
    let noisy = shape_images(50, 0..=2, 0.25, &mut Random::new(6)).unwrap();
    let noise = noisy.features().try_sub(clean.features()).unwrap();
    let variance = noise.map(|v| v * v).mean().unwrap();
    assert!(
        (variance.sqrt() - 0.25).abs() < 0.01,
        "std {}",
        variance.sqrt()
    );
}

#[test]
fn impossible_requests_are_errors() {
    let mut random = Random::new(7);
    assert!(matches!(
        draw(Shape::Plus, 6, 0, 0.0, &mut random),
        Err(NnError::InvalidSetting { value, .. }) if value == 6.0
    ));
    assert!(draw(Shape::Plus, 0, 6, 0.0, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, -1.0, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, f64::NAN, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, f64::INFINITY, &mut random).is_err());
    assert_eq!(
        shape_images(0, 0..=2, 0.0, &mut random).err(),
        Some(NnError::Zero {
            what: "images per class"
        })
    );
    assert!(shape_images(1, 0..=6, 0.0, &mut random).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let backwards = shape_images(1, 3..=2, 0.0, &mut random);
    assert!(backwards.is_err());
}
