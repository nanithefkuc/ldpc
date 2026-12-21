use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled};
use crate::code::{BinaryCode, WeightedCode};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use fgf::{Elem, FieldBuffer, FieldElem};
use fgraph::topology::TannerGraph;
use gfm::bits::{BitMatrix, Ple as BitPle};
use gfm::dense::{Matrix, Ple as DensePle};

pub(crate) struct CertificationResult {
    pub(crate) rank: usize,
    pub(crate) independent_active_rows: Box<[u32]>,
    pub(crate) default_info_set: Box<[usize]>,
}

pub(crate) struct TriangularPartition {
    pub(crate) t_rows: Vec<u32>,
    pub(crate) t_cols: Vec<u32>,
    pub(crate) rem_rows: Vec<u32>,
    pub(crate) rem_cols: Vec<u32>,
    pub(crate) row_to_t_idx: Vec<u32>,
    pub(crate) col_to_t_idx: Vec<u32>,
}

/// Deterministic greedy degree-1 row peeling over `rows` (subsets of active checks)
/// and `cols` (subsets of variable columns).
///
/// Tie-breaking: always selects the smallest original row index with remaining
/// column degree 1. Produces `t_rows`, `t_cols` such that `H[t_rows, t_cols]`
/// is strictly lower triangular with nonzero diagonal entries.
pub(crate) fn peel_lower_triangular(
    graph: &TannerGraph,
    rows: &[u32],
    cols: &[u32],
) -> Result<TriangularPartition, Error> {
    let total_rows = graph.check_count() as usize;
    let total_cols = graph.variable_count() as usize;
    let mut row_alive = alloc_vec_filled(total_rows, false)?;
    let mut col_alive = alloc_vec_filled(total_cols, false)?;
    for &r in rows {
        row_alive[r as usize] = true;
    }
    for &c in cols {
        col_alive[c as usize] = true;
    }

    let mut row_deg = alloc_vec_filled(total_rows, 0u32)?;
    let mut row_xor = alloc_vec_filled(total_rows, 0u32)?;
    let mut deg1_rows = BTreeSet::new();

    for &r in rows {
        let mut deg = 0u32;
        let mut xor = 0u32;
        if let Some(neighbors) = graph.check_neighbors(r) {
            for &c in neighbors {
                if col_alive[c as usize] {
                    deg += 1;
                    xor ^= c;
                }
            }
        }
        row_deg[r as usize] = deg;
        row_xor[r as usize] = xor;
        if deg == 1 {
            deg1_rows.insert(r);
        }
    }

    let mut t_rows = Vec::new();
    let mut t_cols = Vec::new();
    let mut row_to_t_idx = alloc_vec_filled(total_rows, u32::MAX)?;
    let mut col_to_t_idx = alloc_vec_filled(total_cols, u32::MAX)?;

    while let Some(r) = deg1_rows.pop_first() {
        let r_idx = r as usize;
        if !row_alive[r_idx] || row_deg[r_idx] != 1 {
            continue;
        }
        let c = row_xor[r_idx];
        let c_idx = c as usize;
        if !col_alive[c_idx] {
            continue;
        }
        let t_pos = u32::try_from(t_rows.len()).expect("t_rows <= total_rows fits u32");
        row_alive[r_idx] = false;
        col_alive[c_idx] = false;
        row_to_t_idx[r_idx] = t_pos;
        col_to_t_idx[c_idx] = t_pos;
        t_rows.push(r);
        t_cols.push(c);

        if let Some(edges) = graph.variable_edges(c) {
            for &edge in edges {
                let r2 = graph.edge_check(edge).expect("valid edge");
                let r2_idx = r2 as usize;
                if row_alive[r2_idx] {
                    let prev_deg = row_deg[r2_idx];
                    debug_assert!(prev_deg >= 1);
                    row_deg[r2_idx] = prev_deg - 1;
                    row_xor[r2_idx] ^= c;
                    if prev_deg == 2 {
                        deg1_rows.insert(r2);
                    } else if prev_deg == 1 {
                        deg1_rows.remove(&r2);
                    }
                }
            }
        }
    }

    let mut rem_rows = Vec::with_capacity(rows.len() - t_rows.len());
    for &r in rows {
        if row_alive[r as usize] {
            rem_rows.push(r);
        }
    }
    let mut rem_cols = Vec::with_capacity(cols.len() - t_cols.len());
    for &c in cols {
        if col_alive[c as usize] {
            rem_cols.push(c);
        }
    }

    Ok(TriangularPartition {
        t_rows,
        t_cols,
        rem_rows,
        rem_cols,
        row_to_t_idx,
        col_to_t_idx,
    })
}

fn finish_certification(
    n: usize,
    t_rows: &[u32],
    t_cols: &[u32],
    extra_rows: &[u32],
    extra_cols: &[u32],
) -> Result<CertificationResult, Error> {
    let rank = t_rows.len() + extra_rows.len();
    debug_assert_eq!(rank, t_cols.len() + extra_cols.len());

    let mut indep_rows = Vec::with_capacity(rank);
    indep_rows.extend_from_slice(t_rows);
    indep_rows.extend_from_slice(extra_rows);
    indep_rows.sort_unstable();

    let mut is_parity = alloc_vec_filled(n, false)?;
    for &c in t_cols {
        is_parity[c as usize] = true;
    }
    for &c in extra_cols {
        is_parity[c as usize] = true;
    }
    let k = n - rank;
    let mut info = Vec::with_capacity(k);
    for (col, &p) in is_parity.iter().enumerate() {
        if !p {
            info.push(col);
        }
    }
    Ok(CertificationResult {
        rank,
        independent_active_rows: indep_rows.into_boxed_slice(),
        default_info_set: info.into_boxed_slice(),
    })
}

pub(crate) fn certify_binary(code: &BinaryCode) -> Result<CertificationResult, Error> {
    let n = code.variable_count();
    let m_act = code.active_check_count();
    if n == 0 || m_act == 0 {
        let info: Vec<usize> = (0..n).collect();
        return Ok(CertificationResult {
            rank: 0,
            independent_active_rows: alloc_boxed_filled(0, 0)?,
            default_info_set: info.into_boxed_slice(),
        });
    }

    let all_rows: Vec<u32> = (0..m_act as u32).collect();
    let all_cols: Vec<u32> = (0..n as u32).collect();
    let part = peel_lower_triangular(code.graph(), &all_rows, &all_cols)?;
    let t = part.t_rows.len();

    if part.rem_rows.is_empty() || part.rem_cols.is_empty() {
        return finish_certification(n, &part.t_rows, &part.t_cols, &[], &[]);
    }

    let m_rem = part.rem_rows.len();
    let n_rem = part.rem_cols.len();
    let mut rem_col_pos = alloc_vec_filled(n, u32::MAX)?;
    for (pos, &c) in part.rem_cols.iter().enumerate() {
        rem_col_pos[c as usize] = pos as u32;
    }

    // Order residual columns from right to left so PLE selects trailing
    // dual-diagonal / lower-triangular parity columns as pivots first, keeping
    // the leading systematic coordinates in `default_info_set`.
    let mut schur = BitMatrix::zeros(m_rem, n_rem).map_err(Error::from_gfm_capacity)?;
    if m_rem <= n_rem {
        let mut y = alloc_vec_filled(t, false)?;
        for (i, &r) in part.rem_rows.iter().enumerate() {
            y.fill(false);
            if let Some(neighbors) = code.graph().check_neighbors(r) {
                for &col in neighbors {
                    let t_c = part.col_to_t_idx[col as usize];
                    if t_c != u32::MAX {
                        y[t_c as usize] = true;
                    } else {
                        let pos = rem_col_pos[col as usize];
                        debug_assert_ne!(pos, u32::MAX);
                        schur.set(i, n_rem - 1 - pos as usize, true);
                    }
                }
            }
            for k in (0..t).rev() {
                if !y[k] {
                    continue;
                }
                let piv_row = part.t_rows[k];
                let piv_col = part.t_cols[k];
                if let Some(neighbors) = code.graph().check_neighbors(piv_row) {
                    for &col in neighbors {
                        if col == piv_col {
                            continue;
                        }
                        let t_c = part.col_to_t_idx[col as usize];
                        if t_c != u32::MAX {
                            y[t_c as usize] ^= true;
                        } else {
                            let pos = rem_col_pos[col as usize];
                            debug_assert_ne!(pos, u32::MAX);
                            let rev_col = n_rem - 1 - pos as usize;
                            let cur = schur.get(i, rev_col);
                            schur.set(i, rev_col, !cur);
                        }
                    }
                }
            }
        }
    } else {
        let mut z = alloc_vec_filled(t, false)?;
        let mut b_col = alloc_vec_filled(t, false)?;
        for (j, &rem_c) in part.rem_cols.iter().enumerate() {
            b_col.fill(false);
            if let Some(edges) = code.graph().variable_edges(rem_c) {
                for &edge in edges {
                    let row = code.graph().edge_check(edge).expect("valid edge");
                    let t_r = part.row_to_t_idx[row as usize];
                    if t_r != u32::MAX {
                        b_col[t_r as usize] = true;
                    }
                }
            }
            for k in 0..t {
                let mut acc = b_col[k];
                let piv_row = part.t_rows[k];
                let piv_col = part.t_cols[k];
                if let Some(neighbors) = code.graph().check_neighbors(piv_row) {
                    for &col in neighbors {
                        if col == piv_col {
                            continue;
                        }
                        let t_c = part.col_to_t_idx[col as usize];
                        if t_c != u32::MAX {
                            acc ^= z[t_c as usize];
                        }
                    }
                }
                z[k] = acc;
            }
            let rev_col = n_rem - 1 - j;
            for (i, &rem_r) in part.rem_rows.iter().enumerate() {
                let mut val = false;
                if let Some(neighbors) = code.graph().check_neighbors(rem_r) {
                    for &col in neighbors {
                        if col == rem_c {
                            val ^= true;
                        } else {
                            let t_c = part.col_to_t_idx[col as usize];
                            if t_c != u32::MAX {
                                val ^= z[t_c as usize];
                            }
                        }
                    }
                }
                if val {
                    schur.set(i, rev_col, true);
                }
            }
        }
    }

    let mut scratch = gfm::bits::PleScratch::new();
    let ple = BitPle::decompose(schur, &mut scratch);
    let extra_rows: Vec<u32> = ple.pivot_rows().iter().map(|&r| part.rem_rows[r]).collect();
    let extra_cols: Vec<u32> = ple
        .col_rank_profile()
        .iter()
        .map(|&c| part.rem_cols[n_rem - 1 - c])
        .collect();

    finish_certification(n, &part.t_rows, &part.t_cols, &extra_rows, &extra_cols)
}

pub(crate) fn certify_weighted<F: FieldBuffer>(
    code: &WeightedCode<F>,
) -> Result<CertificationResult, Error> {
    let n = code.variable_count();
    let m_act = code.active_check_count();
    if n == 0 || m_act == 0 {
        let info: Vec<usize> = (0..n).collect();
        return Ok(CertificationResult {
            rank: 0,
            independent_active_rows: alloc_boxed_filled(0, 0)?,
            default_info_set: info.into_boxed_slice(),
        });
    }

    let topo = code.graph().topology();
    let all_rows: Vec<u32> = (0..m_act as u32).collect();
    let all_cols: Vec<u32> = (0..n as u32).collect();
    let part = peel_lower_triangular(topo, &all_rows, &all_cols)?;
    let t = part.t_rows.len();

    if part.rem_rows.is_empty() || part.rem_cols.is_empty() {
        return finish_certification(n, &part.t_rows, &part.t_cols, &[], &[]);
    }

    let m_rem = part.rem_rows.len();
    let n_rem = part.rem_cols.len();
    let mut rem_col_pos = alloc_vec_filled(n, u32::MAX)?;
    for (pos, &c) in part.rem_cols.iter().enumerate() {
        rem_col_pos[c as usize] = pos as u32;
    }

    // Precompute inverses of triangular diagonal pivots T_{kk}^{-1}.
    let mut diag_inv = alloc_vec_filled(t, Elem::<F>::ZERO)?;
    for k in 0..t {
        let piv_row = part.t_rows[k];
        let piv_col = part.t_cols[k];
        let vars = topo.check_neighbors(piv_row).expect("valid row");
        let weights = code.graph().check_weights(piv_row).expect("valid row");
        let idx = vars.binary_search(&piv_col).expect("pivot col in row");
        diag_inv[k] = weights[idx].get().inv();
    }

    let mut schur = Matrix::<F>::zeros(m_rem, n_rem).map_err(Error::from_gfm_capacity)?;
    if m_rem <= n_rem {
        let mut y = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        for (i, &r) in part.rem_rows.iter().enumerate() {
            y.fill(Elem::<F>::ZERO);
            let vars = topo.check_neighbors(r).expect("valid row");
            let weights = code.graph().check_weights(r).expect("valid row");
            for (&col, &w) in vars.iter().zip(weights) {
                let t_c = part.col_to_t_idx[col as usize];
                if t_c != u32::MAX {
                    y[t_c as usize] = w.get();
                } else {
                    let pos = rem_col_pos[col as usize];
                    debug_assert_ne!(pos, u32::MAX);
                    schur.set(i, pos as usize, w.get());
                }
            }
            for k in (0..t).rev() {
                let y_k = y[k];
                if y_k.is_zero() {
                    continue;
                }
                let scaled = y_k.mul(diag_inv[k]);
                y[k] = scaled;
                let piv_row = part.t_rows[k];
                let piv_col = part.t_cols[k];
                let p_vars = topo.check_neighbors(piv_row).expect("valid row");
                let p_weights = code.graph().check_weights(piv_row).expect("valid row");
                for (&col, &w) in p_vars.iter().zip(p_weights) {
                    if col == piv_col {
                        continue;
                    }
                    let contrib = scaled.mul(w.get());
                    let t_c = part.col_to_t_idx[col as usize];
                    if t_c != u32::MAX {
                        y[t_c as usize] = y[t_c as usize].sub(contrib);
                    } else {
                        let pos = rem_col_pos[col as usize];
                        debug_assert_ne!(pos, u32::MAX);
                        let cur = schur.get(i, pos as usize);
                        schur.set(i, pos as usize, cur.sub(contrib));
                    }
                }
            }
        }
    } else {
        let mut z = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        let mut b_col = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        for (j, &rem_c) in part.rem_cols.iter().enumerate() {
            b_col.fill(Elem::<F>::ZERO);
            if let Some(edges) = topo.variable_edges(rem_c) {
                for &edge in edges {
                    let row = topo.edge_check(edge).expect("valid edge");
                    let t_r = part.row_to_t_idx[row as usize];
                    if t_r != u32::MAX {
                        let w = code
                            .graph()
                            .edge_coefficient(edge)
                            .expect("valid edge weight");
                        b_col[t_r as usize] = w;
                    }
                }
            }
            for k in 0..t {
                let mut acc = b_col[k];
                let piv_row = part.t_rows[k];
                let piv_col = part.t_cols[k];
                let p_vars = topo.check_neighbors(piv_row).expect("valid row");
                let p_weights = code.graph().check_weights(piv_row).expect("valid row");
                for (&col, &w) in p_vars.iter().zip(p_weights) {
                    if col == piv_col {
                        continue;
                    }
                    let t_c = part.col_to_t_idx[col as usize];
                    if t_c != u32::MAX {
                        acc = acc.sub(w.get().mul(z[t_c as usize]));
                    }
                }
                z[k] = acc.mul(diag_inv[k]);
            }
            for (i, &rem_r) in part.rem_rows.iter().enumerate() {
                let mut val = Elem::<F>::ZERO;
                let vars = topo.check_neighbors(rem_r).expect("valid row");
                let weights = code.graph().check_weights(rem_r).expect("valid row");
                for (&col, &w) in vars.iter().zip(weights) {
                    if col == rem_c {
                        val = val.add(w.get());
                    } else {
                        let t_c = part.col_to_t_idx[col as usize];
                        if t_c != u32::MAX {
                            val = val.sub(w.get().mul(z[t_c as usize]));
                        }
                    }
                }
                schur.set(i, j, val);
            }
        }
    }

    let ple = DensePle::decompose(schur);
    let extra_rows: Vec<u32> = ple.pivot_rows().iter().map(|&r| part.rem_rows[r]).collect();
    let extra_cols: Vec<u32> = ple
        .col_rank_profile()
        .iter()
        .map(|&c| part.rem_cols[c])
        .collect();

    finish_certification(n, &part.t_rows, &part.t_cols, &extra_rows, &extra_cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{BinaryCode, WeightedCode};
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldElem, FiniteField};
    use fgraph::weight::Weighted;
    use gfm::bits::BitMatrix;
    use gfm::dense::Matrix;
    use linear_code::code::{Code, Dimension, Gf1, Membership, Syndrome};

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn binary_endpoints_and_logical_zero_rows() {
        let empty = BinaryCode::from_csr(0, &[0], &[]).unwrap();
        let c_empty = empty.certify().unwrap();
        assert_eq!(c_empty.length(), 0);
        assert_eq!(c_empty.dimension(), 0);
        assert_eq!(c_empty.rank(), 0);

        let full = BinaryCode::from_csr(4, &[0], &[]).unwrap();
        let c_full = full.certify().unwrap();
        assert_eq!(c_full.dimension(), 4);
        assert_eq!(c_full.default_information_set(), &[0, 1, 2, 3]);

        // Logical matrix with zero row at index 1, redundant row at index 2.
        let mut h = BitMatrix::zeros(4, 5).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        h.set(0, 2, true);
        // row 1 is all zero
        h.set(2, 0, true);
        h.set(2, 1, true);
        h.set(2, 2, true);
        h.set(3, 2, true);
        h.set(3, 3, true);
        h.set(3, 4, true);

        let code = BinaryCode::from_parity_check(&h).unwrap();
        assert_eq!(code.logical_check_count(), 4);
        assert_eq!(code.active_check_count(), 3);
        assert_eq!(code.to_bit_matrix().unwrap(), h);

        let cert = code.certify().unwrap();
        assert_eq!(cert.rank(), 2);
        assert_eq!(cert.dimension(), 3);
        assert_eq!(cert.check_count(), 4);

        let mut word = [Elem::<Gf1>::ZERO; 5];
        word[0] = Elem::<Gf1>::ONE;
        word[1] = Elem::<Gf1>::ONE;
        cert.membership_workspace().unwrap();
        assert!(cert.contains(&word, &mut ()).unwrap());
        let mut syn = [Elem::<Gf1>::ONE; 4];
        cert.syndrome_workspace().unwrap();
        cert.syndrome_into(&word, &mut syn, &mut ()).unwrap();
        assert_eq!(syn, [Elem::<Gf1>::ZERO; 4]);

        // All-zero matrix with 3 logical rows, 0 active rows.
        let zero_h = BitMatrix::zeros(3, 2).unwrap();
        let zcode = BinaryCode::from_parity_check(&zero_h).unwrap();
        assert_eq!(zcode.logical_check_count(), 3);
        assert_eq!(zcode.active_check_count(), 0);
        assert_eq!(zcode.active_to_logical(), Some(&[][..]));
        let zcert = zcode.certify().unwrap();
        assert_eq!(zcert.dimension(), 2);
        let mut zsyn = [Elem::<Gf1>::ONE; 3];
        zcert
            .syndrome_into(&[Elem::<Gf1>::ONE; 2], &mut zsyn, &mut ())
            .unwrap();
        assert_eq!(zsyn, [Elem::<Gf1>::ZERO; 3]);
    }

    #[test]
    fn binary_and_weighted_schur_branches() {
        let mut h = BitMatrix::zeros(5, 4).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        h.set(1, 1, true);
        h.set(1, 2, true);
        h.set(2, 0, true);
        h.set(2, 2, true);
        h.set(3, 0, true);
        h.set(3, 1, true);
        h.set(3, 2, true);
        h.set(4, 2, true);
        h.set(4, 3, true);
        let mut h_gt = BitMatrix::zeros(6, 5).unwrap();
        for r in 0..5 {
            for c in 0..4 {
                if h.get(r, c) {
                    h_gt.set(r, c, true);
                }
            }
        }
        h_gt.set(4, 4, true); // row 4 has cols [2,3,4], row 5 has [4] -> t=1 (row5,col4), m_rem=5 > n_rem=4!
        h_gt.set(5, 4, true);
        let code_gt = BinaryCode::from_parity_check(&h_gt).unwrap();
        let cert_gt = code_gt.certify().unwrap();
        let mut ple_s = gfm::bits::PleScratch::new();
        let dense_ple = BitPle::decompose(h_gt, &mut ple_s);
        assert_eq!(cert_gt.rank(), dense_ple.rank());
        assert_eq!(cert_gt.dimension(), 5 - dense_ple.rank());

        // Odd-characteristic weighted code over Mersenne31 (testing both m_rem <= n_rem and m_rem > n_rem).
        let e2 = Elem::<Mersenne31>::from_raw(2);
        let e3 = Elem::<Mersenne31>::from_raw(3);
        let e5 = Elem::<Mersenne31>::from_raw(5);
        let mut m_odd = Matrix::<Mersenne31>::zeros(4, 5).unwrap();
        // row 0: [1, 2, 0, 0, 0] (t=0? make row 3 deg-1 on col 4 + row 2 touches col 4)
        m_odd.set(0, 0, Elem::<Mersenne31>::ONE);
        m_odd.set(0, 1, e2);
        m_odd.set(1, 1, e3);
        m_odd.set(1, 2, e5);
        m_odd.set(2, 0, e2);
        m_odd.set(2, 2, Elem::<Mersenne31>::ONE);
        m_odd.set(2, 4, e3);
        m_odd.set(3, 4, e5); // deg-1 pivot (row 3, col 4), then m_rem=3 <= n_rem=4
        let wcode = WeightedCode::from_parity_check(&m_odd).unwrap();
        assert_eq!(wcode.to_dense().unwrap(), m_odd);
        let wcert = wcode.certify().unwrap();
        let wple = DensePle::decompose(m_odd);
        assert_eq!(wcert.rank(), wple.rank());

        // Weighted m_rem > n_rem over GF(256)
        let g = Elem::<Gf256>::from_index(3).unwrap();
        let g2 = g.mul(g);
        let mut m_gt = Matrix::<Gf256>::zeros(5, 4).unwrap();
        m_gt.set(0, 0, Elem::<Gf256>::ONE);
        m_gt.set(0, 1, g);
        m_gt.set(1, 1, g2);
        m_gt.set(1, 2, Elem::<Gf256>::ONE);
        m_gt.set(2, 0, g);
        m_gt.set(2, 2, g2);
        m_gt.set(3, 0, Elem::<Gf256>::ONE);
        m_gt.set(3, 1, Elem::<Gf256>::ONE);
        m_gt.set(3, 2, Elem::<Gf256>::ONE);
        m_gt.set(3, 3, g);
        m_gt.set(4, 3, g2);
        let wgt = WeightedCode::from_parity_check(&m_gt).unwrap();
        let wgt_cert = wgt.certify().unwrap();
        assert_eq!(wgt_cert.rank(), DensePle::decompose(m_gt).rank());
        assert_eq!(
            WeightedCode::from_csr(
                4,
                &[0, 2, 4],
                &[0, 1, 2, 3],
                &[
                    Weighted::new(Elem::<Gf256>::ONE).unwrap(),
                    Weighted::new(g).unwrap(),
                    Weighted::new(g2).unwrap(),
                    Weighted::new(Elem::<Gf256>::ONE).unwrap(),
                ]
            )
            .unwrap()
            .certify()
            .unwrap()
            .dimension(),
            2
        );
    }
}
