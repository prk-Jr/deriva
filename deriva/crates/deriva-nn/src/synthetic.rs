//! Datasets generated from a formula, so that everyone has the same data.

use deriva_tensor::Tensor;

use crate::{Dataset, NnError, Random};

/// Points on interleaved spiral arms in the plane, one arm per class, with
/// normal noise added to both coordinates. Straight lines cannot separate them.
///
/// # Errors
///
/// [`NnError::Zero`] without points or classes, and
/// [`NnError::InvalidSetting`] for noise that is negative or not finite.
pub fn spirals(
    per_class: usize,
    classes: usize,
    noise: f64,
    random: &mut Random,
) -> Result<Dataset, NnError> {
    for (what, count) in [("points per class", per_class), ("classes", classes)] {
        if count == 0 {
            return Err(NnError::Zero { what });
        }
    }
    if !(noise.is_finite() && noise >= 0.0) {
        let name = "noise";
        return Err(NnError::InvalidSetting { name, value: noise });
    }
    let count = deriva_tensor::shape::element_count(&[per_class, classes, 2])?;
    let mut data = Vec::with_capacity(count);
    let mut labels = Vec::with_capacity(per_class * classes);
    for class in 0..classes {
        let start = std::f64::consts::TAU * class as f64 / classes as f64;
        for point in 0..per_class {
            // Along the arm the radius grows to 1 while the angle turns by 4.
            let t = (point as f64 + 0.5) / per_class as f64;
            let angle = start + 4.0 * t;
            data.push(t * angle.cos() + noise * random.normal());
            data.push(t * angle.sin() + noise * random.normal());
            labels.push(class);
        }
    }
    let features = Tensor::from_vec(data, &[per_class * classes, 2])?;
    Dataset::new(features, labels, classes)
}
