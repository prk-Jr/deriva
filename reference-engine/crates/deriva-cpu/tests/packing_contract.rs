//! Packing boundary contracts.
use deriva_cpu::packing::{MR, NR, kernel, pack_columns, pack_rows};
#[test]
fn empty_panels_clear_reused_buffers() {
    for (rows, cols) in [(0, 0), (0, 3), (3, 0)] {
        let mut out = vec![9.0];
        pack_rows(&mut out, &[], 0, rows, cols);
        assert!(out.is_empty());
        out.push(9.0);
        pack_columns(&mut out, &[], rows, cols);
        assert!(out.is_empty());
    }
}

#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_mismatched_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR], &[]);
}
#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_partial_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR + 1], &[1.0; NR]);
}
#[test]
#[should_panic(expected = "packed panel size overflow")]
fn packing_overflow_is_explicit() {
    pack_rows(&mut Vec::new(), &[], 1, usize::MAX, 2);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn column_packing_overflow_is_explicit() {
    pack_columns(&mut Vec::new(), &[], usize::MAX, 2);
}

#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_partial_b_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR], &[1.0; NR + 1]);
}

#[test]
#[should_panic]
fn row_packing_rejects_short_input() {
    pack_rows(&mut Vec::new(), &[1.0], 2, 2, 2);
}

#[test]
#[should_panic]
fn column_packing_rejects_short_input() {
    pack_columns(&mut Vec::new(), &[1.0], 2, 2);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn column_padding_roundup_overflow_is_explicit() {
    pack_columns(&mut Vec::new(), &[], 1, usize::MAX);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn row_panel_product_overflow_is_explicit() {
    pack_rows(&mut Vec::new(), &[], 0, 1, usize::MAX);
}
