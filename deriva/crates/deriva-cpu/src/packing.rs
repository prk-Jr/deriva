//! Packed panels and the small kernel at the centre of a fast matrix product.

/// Rows of the result that the kernel computes at once.
pub const MR: usize = 4;

/// Columns of the result that the kernel computes at once.
pub const NR: usize = 8;

/// Copies the block of `rows` rows and `cols` columns at the start of `a`
/// (whose rows are `stride` apart) into strips of [`MR`] rows.
///
/// Inside a strip the elements of one column are next to each other, and the
/// columns follow in order. Missing rows of the last strip are zeros.
///
/// # Panics
///
/// If `a` does not hold the block, or the padded size overflows.
pub fn pack_rows(out: &mut Vec<f64>, a: &[f64], stride: usize, rows: usize, cols: usize) {
    out.clear();
    if rows == 0 || cols == 0 {
        return;
    }
    let size = rows
        .div_ceil(MR)
        .checked_mul(MR)
        .and_then(|n| n.checked_mul(cols))
        .expect("packed panel size overflow");
    out.resize(size, 0.0);
    for (strip, first) in out.chunks_exact_mut(MR * cols).zip((0..rows).step_by(MR)) {
        for r in 0..MR.min(rows - first) {
            let start = (first + r) * stride;
            let row = &a[start..start + cols];
            for (column, &x) in strip.chunks_exact_mut(MR).zip(row) {
                column[r] = x;
            }
        }
    }
}

/// Copies `rows` complete rows of `b`, each `cols` long, into strips of
/// [`NR`] columns.
///
/// Inside a strip the elements of one row are next to each other, and the rows
/// follow in order. Missing columns of the last strip are zeros.
///
/// # Panics
///
/// If `b` does not hold the rows, or the padded size overflows.
pub fn pack_columns(out: &mut Vec<f64>, b: &[f64], rows: usize, cols: usize) {
    out.clear();
    if rows == 0 || cols == 0 {
        return;
    }
    let size = cols
        .div_ceil(NR)
        .checked_mul(NR)
        .and_then(|n| n.checked_mul(rows))
        .expect("packed panel size overflow");
    out.resize(size, 0.0);
    for (strip, first) in out.chunks_exact_mut(NR * rows).zip((0..cols).step_by(NR)) {
        let width = NR.min(cols - first);
        for (p, row) in strip.chunks_exact_mut(NR).enumerate() {
            let start = p * cols + first;
            row[..width].copy_from_slice(&b[start..start + width]);
        }
    }
}

/// Adds one packed strip of `a` times one packed strip of `b` to `tile`.
///
/// Every element of the tile receives its products one at a time, in order,
/// exactly as the textbook loops would add them.
///
/// # Panics
///
/// If packed lengths are not complete strips of equal depth.
#[inline]
pub fn kernel(tile: &mut [[f64; NR]; MR], a: &[f64], b: &[f64]) {
    assert!(
        a.len() % MR == 0 && b.len() % NR == 0 && a.len() / MR == b.len() / NR,
        "packed kernel lengths"
    );
    let mut sums = *tile;
    for (a_column, b_row) in a.chunks_exact(MR).zip(b.chunks_exact(NR)) {
        for (row, &x) in sums.iter_mut().zip(a_column) {
            for (sum, &y) in row.iter_mut().zip(b_row) {
                *sum += x * y;
            }
        }
    }
    *tile = sums;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_packed_column_by_column_and_padded() {
        // A 5 by 2 block inside a matrix with rows 3 apart.
        let a: Vec<f64> = (0..15).map(f64::from).collect();
        let mut out = vec![9.0; 100];
        pack_rows(&mut out, &a, 3, 5, 2);
        assert_eq!(out[..8], [0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0]);
        assert_eq!(out[8..], [12.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn columns_are_packed_row_by_row_and_padded() {
        // Two rows of 9: one full strip of 8 columns, and one column left over.
        let b: Vec<f64> = (0..18).map(f64::from).collect();
        let mut out = vec![9.0; 100];
        pack_columns(&mut out, &b, 2, 9);
        assert_eq!(out[..8], b[..8]);
        assert_eq!(out[8..16], b[9..17]);
        assert_eq!(out[16..24], [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out[24..], [17.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_kernel_adds_to_what_the_tile_holds() {
        let mut tile = [[100.0; NR]; MR];
        let a: Vec<f64> = (1..=8).map(f64::from).collect();
        let b: Vec<f64> = (1..=16).map(f64::from).collect();
        kernel(&mut tile, &a, &b);
        for r in 0..MR {
            for c in 0..NR {
                let expected = a[r] * b[c] + a[MR + r] * b[NR + c];
                assert_eq!(tile[r][c], 100.0 + expected);
            }
        }
    }

    #[test]
    fn the_kernel_adds_in_order() {
        // (1 + 1e16) - 1e16 is 0; 1 + (1e16 - 1e16) would be 1.
        let mut tile = [[1.0; NR]; MR];
        let mut a = [1e16; 2 * MR];
        a[MR..].fill(-1e16);
        kernel(&mut tile, &a, &[1.0; 2 * NR]);
        assert_eq!(tile, [[0.0; NR]; MR]);
    }
}
