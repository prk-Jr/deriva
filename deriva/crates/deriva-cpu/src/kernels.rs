//! Plain loops over slices: the work one core does on one piece of data.

/// Writes `f(x)` for every element of `input` into `out`.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn map_into<F>(out: &mut [f64], input: &[f64], f: F)
where
    F: Fn(f64) -> f64,
{
    assert_eq!(out.len(), input.len(), "map_into: lengths differ");
    for (o, &x) in out.iter_mut().zip(input) {
        *o = f(x);
    }
}

/// Writes `f(x, y)` for every pair of matching elements into `out`.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn zip_into<F>(out: &mut [f64], a: &[f64], b: &[f64], f: F)
where
    F: Fn(f64, f64) -> f64,
{
    assert_eq!(out.len(), a.len(), "zip_into: lengths differ");
    assert_eq!(out.len(), b.len(), "zip_into: lengths differ");
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = f(x, y);
    }
}

/// The larger of two values, or NaN if either is NaN. Equal values keep `a`.
pub fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b <= a { a } else { b }
}

/// The largest value, NaN if any value is NaN, `-∞` for no values.
pub fn max_of(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(f64::NEG_INFINITY, |best, &x| larger(best, x))
}

/// Adds with eight independent running totals.
///
/// The totals do not depend on each other, so the compiler may update several
/// of them with one SIMD instruction. The grouping differs from a left-to-right
/// sum, and so may the last digits.
pub fn sum_lanes(values: &[f64]) -> f64 {
    const LANES: usize = 8;
    let mut totals = [0.0; LANES];
    let mut chunks = values.chunks_exact(LANES);
    for chunk in &mut chunks {
        for (total, &x) in totals.iter_mut().zip(chunk) {
            *total += x;
        }
    }
    let rest = chunks.remainder().iter().fold(0.0, |sum, &x| sum + x);
    totals.iter().fold(rest, |sum, &x| sum + x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_and_zip_visit_every_position() {
        let mut out = [0.0; 3];
        map_into(&mut out, &[1.0, 2.0, 3.0], |x| x * 10.0);
        assert_eq!(out, [10.0, 20.0, 30.0]);
        zip_into(&mut out, &[5.0, 6.0, 7.0], &[1.0, 2.0, 4.0], |x, y| x - y);
        assert_eq!(out, [4.0, 4.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "map_into: lengths differ")]
    fn map_rejects_a_short_output() {
        map_into(&mut [0.0], &[1.0, 2.0], |x| x);
    }

    #[test]
    #[should_panic(expected = "zip_into: lengths differ")]
    fn zip_rejects_a_short_left_input() {
        zip_into(&mut [0.0; 2], &[1.0], &[1.0, 2.0], |x, _| x);
    }

    #[test]
    #[should_panic(expected = "zip_into: lengths differ")]
    fn zip_rejects_a_short_right_input() {
        zip_into(&mut [0.0; 2], &[1.0, 2.0], &[1.0], |x, _| x);
    }

    #[test]
    fn larger_keeps_nan_from_either_side_and_the_first_of_equals() {
        assert!(larger(f64::NAN, 1.0).is_nan());
        assert!(larger(1.0, f64::NAN).is_nan());
        assert_eq!((larger(1.0, 2.0), larger(2.0, 1.0)), (2.0, 2.0));
        assert!(larger(-0.0, 0.0).is_sign_negative());
        assert!(larger(0.0, -0.0).is_sign_positive());
    }

    #[test]
    fn max_of_handles_negatives_nothing_and_nan() {
        assert_eq!(max_of(&[-3.0, -1.0, -2.0]), -1.0);
        assert_eq!(max_of(&[]), f64::NEG_INFINITY);
        for at in 0..3 {
            let mut values = [1.0; 3];
            values[at] = f64::NAN;
            assert!(max_of(&values).is_nan());
        }
    }

    #[test]
    fn lanes_add_every_element_at_every_length() {
        for n in 0..40 {
            let values: Vec<f64> = (1..=n).map(f64::from).collect();
            assert_eq!(sum_lanes(&values), f64::from(n * (n + 1) / 2));
        }
    }

    #[test]
    fn lanes_keep_nan_in_the_body_and_in_the_remainder() {
        for at in 0..19 {
            let mut values = [1.0; 19];
            values[at] = f64::NAN;
            assert!(sum_lanes(&values).is_nan());
        }
    }
}
