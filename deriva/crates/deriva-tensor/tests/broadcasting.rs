//! Broadcasting checked against an independent, slow definition.

mod support;

use deriva_tensor::{Tensor, TensorError, broadcast_shapes};
use support::Random;

/// Element of `t` used at `index` of the broadcast result, by the rules alone.
fn element(t: &Tensor, index: &[usize]) -> f64 {
    let missing = index.len() - t.rank();
    let own: Vec<usize> = t
        .shape()
        .iter()
        .zip(&index[missing..])
        .map(|(&size, &i)| if size == 1 { 0 } else { i })
        .collect();
    t.get(&own).unwrap()
}

/// Two random tensors that broadcast together, of possibly different rank.
fn compatible_pair(random: &mut Random) -> (Tensor, Tensor) {
    let full: Vec<usize> = (0..3).map(|_| random.size(4)).collect();
    let mut operand = || {
        let mut shape = full.clone();
        for size in &mut shape {
            if random.size(3) == 1 {
                *size = 1;
            }
        }
        let skip = random.size(3) - 1;
        random.tensor(&shape[skip..])
    };
    (operand(), operand())
}

#[test]
fn broadcast_addition_matches_the_definition() {
    let mut random = Random(11);
    for _ in 0..300 {
        let (a, b) = compatible_pair(&mut random);
        let shape = broadcast_shapes("test", a.shape(), b.shape()).unwrap();
        let sum = a.try_add(&b).unwrap();
        assert_eq!(sum.shape(), shape);
        for flat in 0..sum.len() {
            // Turn a position in row-major order back into an index.
            let mut rest = flat;
            let mut index = vec![0; shape.len()];
            for axis in (0..shape.len()).rev() {
                index[axis] = rest % shape[axis];
                rest /= shape[axis];
            }
            let expected = element(&a, &index) + element(&b, &index);
            assert_eq!(sum.get(&index), Ok(expected));
        }
    }
}

#[test]
fn broadcasting_is_symmetric() {
    let mut random = Random(12);
    for _ in 0..300 {
        let (a, b) = compatible_pair(&mut random);
        assert_eq!(&a * &b, &b * &a);
    }
}

#[test]
fn summing_back_is_the_mirror_image_of_stretching() {
    // For every x and g: sum(broadcast(x) * g) == sum(x * sum_to_shape(g)).
    // This identity is why the gradient of a broadcast is a sum.
    let mut random = Random(13);
    for _ in 0..300 {
        let (x, other) = compatible_pair(&mut random);
        let shape = broadcast_shapes("test", x.shape(), other.shape()).unwrap();
        let g = random.tensor(&shape);
        let stretched = &x.broadcast_to(&shape).unwrap() * &g;
        let summed = &x * &g.sum_to_shape(x.shape()).unwrap();
        assert_eq!(stretched.sum(), summed.sum());
    }
}

#[test]
fn a_vector_aligns_with_the_last_axis_not_the_first() {
    let matrix = Tensor::zeros(&[2, 3]).unwrap();
    let error = matrix.try_add(&Tensor::arange(2)).unwrap_err();
    assert_eq!(
        error,
        TensorError::ShapeMismatch {
            op: "add",
            left: vec![2, 3],
            right: vec![2]
        }
    );
    let column = Tensor::arange(2).reshape(&[2, 1]).unwrap();
    assert_eq!((&matrix + &column).to_vec(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
}
