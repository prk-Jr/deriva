//! CSR storage: validation, conversion and the product with a dense matrix.

#[path = "../examples/support/csr.rs"]
mod csr;

use csr::{Csr, CsrError};
use deriva_nn::Random;
use deriva_tensor::Tensor;

/// The matrix of the Sparse Tensors theory page, with an empty middle row.
fn theory_matrix() -> Tensor {
    let values = vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    Tensor::from_vec(values, &[3, 4]).unwrap()
}

#[test]
fn the_theory_example_has_the_arrays_and_bytes_on_the_page() {
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let expected = Csr::new(3, 4, vec![2.0, 3.0, 4.0], vec![1, 0, 2], vec![0, 1, 1, 3]).unwrap();
    assert_eq!(a, expected);
    assert_eq!(a.shape(), [3, 4]);
    assert_eq!(a.stored(), 3);
    assert_eq!(a.bytes(), 52);
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[4, 1]).unwrap();
    assert_eq!(a.matmul(&x).unwrap().to_vec(), [4.0, 0.0, 15.0]);
    assert_eq!(a.to_dense(), theory_matrix());
}

#[test]
fn products_match_the_dense_result_bit_for_bit() {
    let mut random = Random::new(5);
    for density in [0.0, 0.03, 0.3, 0.9, 1.0] {
        let sparse = csr::random_matrix(17, 23, density, &mut random);
        let dense = csr::random_matrix(23, 11, 1.0, &mut random);
        let a = Csr::from_dense(&sparse).unwrap();
        let product = a.matmul(&dense).unwrap();
        assert!(csr::same_bits(&product, &sparse.matmul(&dense).unwrap()));
        assert_eq!(a.to_dense(), sparse);
    }
}

#[test]
fn a_dense_row_of_all_values_counts_every_entry() {
    let mut random = Random::new(9);
    let full = csr::random_matrix(4, 6, 1.0, &mut random);
    let a = Csr::from_dense(&full).unwrap();
    assert_eq!(a.stored(), 24);
    assert_eq!(a.bytes(), 12 * 24 + 4 * 5);
}

#[test]
fn negative_zero_is_not_stored_and_explicit_zeros_are_kept() {
    let dense = Tensor::from_vec(vec![-0.0, 1.0], &[1, 2]).unwrap();
    assert_eq!(Csr::from_dense(&dense).unwrap().stored(), 1);
    let explicit = Csr::new(1, 2, vec![0.0, 1.0], vec![0, 1], vec![0, 2]).unwrap();
    assert_eq!(explicit.stored(), 2);
    assert_eq!(explicit.to_dense().to_vec(), [0.0, 1.0]);
}

#[test]
fn zero_sized_shapes_follow_the_dense_definition() {
    let no_rows = Csr::from_dense(&Tensor::zeros(&[0, 3]).unwrap()).unwrap();
    let product = no_rows.matmul(&Tensor::zeros(&[3, 2]).unwrap()).unwrap();
    assert_eq!(product.shape(), [0, 2]);
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let no_columns = a.matmul(&Tensor::zeros(&[4, 0]).unwrap()).unwrap();
    assert_eq!(no_columns.shape(), [3, 0]);
    let empty_inner = Csr::new(2, 0, vec![], vec![], vec![0, 0, 0]).unwrap();
    let zeros = empty_inner
        .matmul(&Tensor::zeros(&[0, 2]).unwrap())
        .unwrap();
    assert_eq!(zeros.to_vec(), [0.0; 4]);
}

#[test]
fn rejects_malformed_offsets() {
    let new = |offsets: Vec<u32>| Csr::new(2, 3, vec![1.0, 2.0], vec![0, 1], offsets);
    let expected = CsrError::OffsetCount {
        expected: 3,
        found: 2,
    };
    assert_eq!(new(vec![0, 2]).unwrap_err(), expected);
    assert_eq!(new(vec![1, 1, 2]).unwrap_err(), CsrError::OffsetEnds);
    assert_eq!(new(vec![0, 1, 1]).unwrap_err(), CsrError::OffsetEnds);
    assert_eq!(
        Csr::new(2, 3, vec![1.0, 2.0], vec![0, 1], vec![0, 3, 2]).unwrap_err(),
        CsrError::DecreasingOffsets { row: 1 }
    );
    let three = Csr::new(3, 3, vec![1.0, 2.0], vec![0, 1], vec![0, 0, 3, 2]);
    assert_eq!(three.unwrap_err(), CsrError::DecreasingOffsets { row: 2 });
}

#[test]
fn rejects_bad_columns() {
    let counts = Csr::new(1, 3, vec![1.0, 2.0], vec![0], vec![0, 2]).unwrap_err();
    let expected = CsrError::ColumnCount {
        values: 2,
        columns: 1,
    };
    assert_eq!(counts, expected);
    let range = Csr::new(2, 3, vec![1.0, 2.0], vec![0, 3], vec![0, 1, 2]).unwrap_err();
    assert_eq!(range, CsrError::ColumnOutOfRange { row: 1, column: 3 });
    let duplicate = Csr::new(1, 3, vec![1.0, 2.0], vec![1, 1], vec![0, 2]).unwrap_err();
    assert_eq!(duplicate, CsrError::UnsortedColumns { row: 0 });
    let descending = Csr::new(1, 3, vec![1.0, 2.0], vec![2, 0], vec![0, 2]).unwrap_err();
    assert_eq!(descending, CsrError::UnsortedColumns { row: 0 });
    // Strictly increasing columns in different rows may repeat.
    assert!(Csr::new(2, 3, vec![1.0, 2.0], vec![1, 1], vec![0, 1, 2]).is_ok());
}

#[test]
fn rejects_non_finite_values_and_operands() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let stored = Csr::new(1, 2, vec![bad], vec![0], vec![0, 1]).unwrap_err();
        assert_eq!(stored, CsrError::NotFinite);
        let dense = Tensor::from_vec(vec![bad, 1.0], &[1, 2]).unwrap();
        assert_eq!(Csr::from_dense(&dense).unwrap_err(), CsrError::NotFinite);
        // Row 1 of the operand meets only an implicit zero of `a`; the dense
        // product would give NaN there, so the sparse one must not answer.
        let a = Csr::from_dense(&Tensor::from_vec(vec![1.0, 0.0], &[1, 2]).unwrap()).unwrap();
        let operand = Tensor::from_vec(vec![1.0, bad], &[2, 1]).unwrap();
        assert!(a.matmul(&operand).is_err());
        assert_eq!(a.matmul(&operand).unwrap_err(), CsrError::NotFinite);
    }
}

#[test]
fn rejects_wrong_ranks_and_inner_sizes() {
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let wrong = a.matmul(&Tensor::zeros(&[3, 2]).unwrap()).unwrap_err();
    assert_eq!(wrong, CsrError::Shape { left: 4, right: 3 });
    let vector = a.matmul(&Tensor::zeros(&[4]).unwrap()).unwrap_err();
    assert_eq!(vector, CsrError::NotAMatrix { rank: 1 });
    let cube = Csr::from_dense(&Tensor::zeros(&[1, 1, 1]).unwrap()).unwrap_err();
    assert_eq!(cube, CsrError::NotAMatrix { rank: 3 });
}

#[test]
fn errors_explain_themselves() {
    let error = CsrError::ColumnOutOfRange { row: 1, column: 3 };
    assert_eq!(error.to_string(), "row 1: column 3 is out of range");
    let error = CsrError::Shape { left: 4, right: 3 };
    assert_eq!(error.to_string(), "inner sizes differ: 4 columns, 3 rows");
}

#[test]
fn same_bits_distinguishes_signed_zeros_and_shapes() {
    let positive = Tensor::from_vec(vec![0.0], &[1, 1]).unwrap();
    let negative = Tensor::from_vec(vec![-0.0], &[1, 1]).unwrap();
    assert!(!csr::same_bits(&positive, &negative));
    assert!(!csr::same_bits(&positive, &Tensor::zeros(&[1]).unwrap()));
    assert!(csr::same_bits(&positive, &positive.clone()));
}

#[test]
fn random_matrices_have_roughly_the_requested_density() {
    let mut random = Random::new(1);
    let stored = |t: &Tensor| t.iter().filter(|v| *v != 0.0).count();
    assert_eq!(stored(&csr::random_matrix(50, 40, 0.0, &mut random)), 0);
    assert_eq!(stored(&csr::random_matrix(50, 40, 1.0, &mut random)), 2000);
    let quarter = stored(&csr::random_matrix(50, 40, 0.25, &mut random));
    assert!((400..600).contains(&quarter), "{quarter}");
    let values = csr::random_matrix(50, 40, 1.0, &mut random);
    assert!(values.iter().all(|v| (-1.0..1.0).contains(&v)));
}
