use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::certify;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use fgf::{Elem, FieldBuffer, FieldElem};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use gfm::bits::{
    BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolveScratch,
};
use gfm::dense::{Matrix, Ple as DensePle, SolveScratch as DenseSolveScratch};
use linear_code::code::Gf1;
use linear_code::error::CodeError;

/// Validates `information_set` (`len == k`, `< n`, distinct) and returns
/// `(var_to_info_idx, parity_cols)`.
#[track_caller]
pub(crate) fn validate_information_set(
    op: &str,
    n: usize,
    k: usize,
    information_set: &[usize],
) -> Result<(Vec<u32>, Vec<u32>), Error> {
    assert_eq!(
        information_set.len(),
        k,
        "{op}: information set has {} coordinates, expected code dimension {k}",
        information_set.len()
    );
    for (idx, &coord) in information_set.iter().enumerate() {
        assert!(
            coord < n,
            "{op}: information coordinate {coord} at index {idx} out of bounds for code length {n}"
        );
    }
    let mut is_info = alloc_vec_filled(n, false)?;
    let mut var_to_info_idx = alloc_vec_filled(n, u32::MAX)?;
    for (idx, &coord) in information_set.iter().enumerate() {
        assert!(
            !is_info[coord],
            "{op}: duplicate information coordinate {coord} at index {idx}"
        );
        is_info[coord] = true;
        var_to_info_idx[coord] = u32::try_from(idx).expect("k <= n fits u32");
    }
    let mut parity_cols = try_reserve_vec(n - k)?;
    for (coord, &info_flag) in is_info.iter().enumerate() {
        if !info_flag {
            parity_cols.push(u32::try_from(coord).expect("n fits u32"));
        }
    }
    Ok((var_to_info_idx, parity_cols))
}

pub(crate) struct Triangulation {
    pub(crate) t_rows: Vec<u32>,
    pub(crate) t_cols: Vec<u32>,
    pub(crate) rem_rows: Vec<u32>,
    pub(crate) gap_cols: Vec<u32>,
    pub(crate) col_to_t_idx: Vec<u32>,
}

/// Deterministic approximate lower triangulation of `H[indep_rows, parity_cols]`.
///
/// Starts from exact degree-1 peeling (`certify::peel_lower_triangular`). When
/// peeling stalls with remaining rows, greedily inactivates the highest-degree
/// alive column in the lowest-degree remaining row (`deg >= 2`) until peeling
/// resumes or `gap_cols.len() > max_gap`.
pub(crate) fn triangulate_parity(
    graph: &TannerGraph,
    indep_rows: &[u32],
    parity_cols: &[u32],
    max_gap: usize,
) -> Result<Option<Triangulation>, Error> {
    let part = certify::peel_lower_triangular(graph, indep_rows, parity_cols)?;
    if part.rem_rows.is_empty() {
        return Ok(Some(Triangulation {
            t_rows: part.t_rows,
            t_cols: part.t_cols,
            rem_rows: Vec::new(),
            gap_cols: Vec::new(),
            col_to_t_idx: part.col_to_t_idx,
        }));
    }

    let total_rows = graph.check_count() as usize;
    let total_cols = graph.variable_count() as usize;
    let mut row_alive = alloc_vec_filled(total_rows, false)?;
    let mut col_alive = alloc_vec_filled(total_cols, false)?;
    for &r in &part.rem_rows {
        row_alive[r as usize] = true;
    }
    for &c in &part.rem_cols {
        col_alive[c as usize] = true;
    }

    let mut row_deg = alloc_vec_filled(total_rows, 0u32)?;
    let mut row_xor = alloc_vec_filled(total_rows, 0u32)?;
    let mut col_deg = alloc_vec_filled(total_cols, 0u32)?;

    for &r in &part.rem_rows {
        let mut deg = 0u32;
        let mut xor = 0u32;
        if let Some(neighbors) = graph.check_neighbors(r) {
            for &c in neighbors {
                if col_alive[c as usize] {
                    deg += 1;
                    xor ^= c;
                    col_deg[c as usize] += 1;
                }
            }
        }
        row_deg[r as usize] = deg;
        row_xor[r as usize] = xor;
    }

    let mut t_rows = part.t_rows;
    let mut t_cols = part.t_cols;
    let mut col_to_t_idx = part.col_to_t_idx;
    let mut gap_cols = Vec::new();
    let mut deg1_rows = BTreeSet::new();

    loop {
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
            let t_pos = u32::try_from(t_rows.len()).expect("t_rows fits u32");
            row_alive[r_idx] = false;
            col_alive[c_idx] = false;
            col_to_t_idx[c_idx] = t_pos;
            t_rows.push(r);
            t_cols.push(c);

            if let Some(edges) = graph.variable_edges(c) {
                for &edge in edges {
                    let r2 = graph.edge_check(edge).expect("valid edge");
                    let r2_idx = r2 as usize;
                    if row_alive[r2_idx] {
                        let prev = row_deg[r2_idx];
                        debug_assert!(prev >= 1);
                        row_deg[r2_idx] = prev - 1;
                        row_xor[r2_idx] ^= c;
                        if prev == 2 {
                            deg1_rows.insert(r2);
                        } else if prev == 1 {
                            deg1_rows.remove(&r2);
                        }
                    }
                }
            }
        }

        let mut best_row: Option<(u32, u32)> = None;
        for &r in &part.rem_rows {
            let r_idx = r as usize;
            if row_alive[r_idx] {
                let d = row_deg[r_idx];
                if d >= 2 && best_row.is_none_or(|(bd, br)| (d, r) < (bd, br)) {
                    best_row = Some((d, r));
                }
            }
        }
        let Some((_, target_row)) = best_row else {
            break;
        };

        let mut best_col: Option<(u32, u32)> = None;
        if let Some(neighbors) = graph.check_neighbors(target_row) {
            for &c in neighbors {
                let c_idx = c as usize;
                if col_alive[c_idx] {
                    let cd = col_deg[c_idx];
                    if best_col.is_none_or(|(bcd, bc)| cd > bcd || (cd == bcd && c < bc)) {
                        best_col = Some((cd, c));
                    }
                }
            }
        }
        let (_, chosen_col) = best_col.expect("row with deg >= 2 has alive neighbors");
        col_alive[chosen_col as usize] = false;
        gap_cols.push(chosen_col);
        if gap_cols.len() > max_gap {
            return Ok(None);
        }

        if let Some(edges) = graph.variable_edges(chosen_col) {
            for &edge in edges {
                let r2 = graph.edge_check(edge).expect("valid edge");
                let r2_idx = r2 as usize;
                if row_alive[r2_idx] {
                    let prev = row_deg[r2_idx];
                    debug_assert!(prev >= 2);
                    row_deg[r2_idx] = prev - 1;
                    row_xor[r2_idx] ^= chosen_col;
                    if prev == 2 {
                        deg1_rows.insert(r2);
                    }
                }
            }
        }
    }

    for &c in &part.rem_cols {
        if col_alive[c as usize] {
            gap_cols.push(c);
        }
    }
    if gap_cols.len() > max_gap || t_rows.is_empty() {
        return Ok(None);
    }

    let mut rem_rows = try_reserve_vec(gap_cols.len())?;
    for &r in &part.rem_rows {
        if row_alive[r as usize] {
            rem_rows.push(r);
        }
    }
    debug_assert_eq!(rem_rows.len(), gap_cols.len());
    rem_rows.sort_unstable();
    gap_cols.sort_unstable();

    Ok(Some(Triangulation {
        t_rows,
        t_cols,
        rem_rows,
        gap_cols,
        col_to_t_idx,
    }))
}

#[derive(Clone)]
pub(crate) struct BinaryCsr {
    pub(crate) rows: usize,
    pub(crate) row_ptr: Box<[usize]>,
    pub(crate) col_idx: Box<[u32]>,
}

impl BinaryCsr {
    #[inline]
    pub(crate) fn row(&self, row: usize) -> &[u32] {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        &self.col_idx[start..end]
    }

    pub(crate) fn mul_elems_xor(&self, x: &[Elem<Gf1>], out: &mut [bool]) {
        debug_assert_eq!(out.len(), self.rows);
        for (row, dst) in out.iter_mut().enumerate() {
            let mut acc = false;
            for &col in self.row(row) {
                acc ^= !x[col as usize].is_zero();
            }
            *dst = acc;
        }
    }

    pub(crate) fn mul_bools_xor(&self, x: &[bool], out: &mut [bool]) {
        debug_assert_eq!(out.len(), self.rows);
        for (row, dst) in out.iter_mut().enumerate() {
            let mut acc = false;
            for &col in self.row(row) {
                acc ^= x[col as usize];
            }
            *dst = acc;
        }
    }
}

pub(crate) struct BinaryCsrBuilder {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    row_buf: Vec<u32>,
}

impl BinaryCsrBuilder {
    pub(crate) fn with_rows(rows: usize) -> Result<Self, Error> {
        let mut row_ptr = try_reserve_vec(rows + 1)?;
        row_ptr.push(0);
        Ok(Self {
            row_ptr,
            col_idx: Vec::new(),
            row_buf: Vec::new(),
        })
    }

    #[inline]
    pub(crate) fn push_entry(&mut self, col: u32) {
        self.row_buf.push(col);
    }

    pub(crate) fn finish_row(&mut self) -> Result<(), Error> {
        self.row_buf.sort_unstable();
        self.col_idx
            .try_reserve(self.row_buf.len())
            .map_err(|_| Error::Allocation {
                bytes: self.row_buf.len() * core::mem::size_of::<u32>(),
            })?;
        self.col_idx.extend_from_slice(&self.row_buf);
        self.row_ptr.push(self.col_idx.len());
        self.row_buf.clear();
        Ok(())
    }

    pub(crate) fn finish(self) -> BinaryCsr {
        BinaryCsr {
            rows: self.row_ptr.len() - 1,
            row_ptr: self.row_ptr.into_boxed_slice(),
            col_idx: self.col_idx.into_boxed_slice(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct WeightedCsr<F: FieldBuffer> {
    pub(crate) rows: usize,
    pub(crate) row_ptr: Box<[usize]>,
    pub(crate) col_idx: Box<[u32]>,
    pub(crate) weights: Box<[Elem<F>]>,
}

impl<F: FieldBuffer> WeightedCsr<F> {
    #[inline]
    pub(crate) fn row(&self, row: usize) -> (&[u32], &[Elem<F>]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_idx[start..end], &self.weights[start..end])
    }

    pub(crate) fn mul_vec(&self, x: &[Elem<F>], out: &mut [Elem<F>]) {
        debug_assert_eq!(out.len(), self.rows);
        for (row, dst) in out.iter_mut().enumerate() {
            let (cols, ws) = self.row(row);
            let mut acc = Elem::<F>::ZERO;
            for (&col, &w) in cols.iter().zip(ws) {
                let v = x[col as usize];
                if !v.is_zero() {
                    acc = acc.add(w.mul(v));
                }
            }
            *dst = acc;
        }
    }
}

pub(crate) struct WeightedCsrBuilder<F: FieldBuffer> {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    weights: Vec<Elem<F>>,
    row_buf: Vec<(u32, Elem<F>)>,
}

impl<F: FieldBuffer> WeightedCsrBuilder<F> {
    pub(crate) fn with_rows(rows: usize) -> Result<Self, Error> {
        let mut row_ptr = try_reserve_vec(rows + 1)?;
        row_ptr.push(0);
        Ok(Self {
            row_ptr,
            col_idx: Vec::new(),
            weights: Vec::new(),
            row_buf: Vec::new(),
        })
    }

    #[inline]
    pub(crate) fn push_entry(&mut self, col: u32, weight: Elem<F>) {
        self.row_buf.push((col, weight));
    }

    pub(crate) fn finish_row(&mut self) -> Result<(), Error> {
        self.row_buf.sort_unstable_by_key(|&(c, _)| c);
        self.col_idx
            .try_reserve(self.row_buf.len())
            .map_err(|_| Error::Allocation {
                bytes: self.row_buf.len() * core::mem::size_of::<u32>(),
            })?;
        self.weights
            .try_reserve(self.row_buf.len())
            .map_err(|_| Error::Allocation {
                bytes: self.row_buf.len() * core::mem::size_of::<Elem<F>>(),
            })?;
        for &(c, w) in &self.row_buf {
            self.col_idx.push(c);
            self.weights.push(w);
        }
        self.row_ptr.push(self.col_idx.len());
        self.row_buf.clear();
        Ok(())
    }

    pub(crate) fn finish(self) -> WeightedCsr<F> {
        WeightedCsr {
            rows: self.row_ptr.len() - 1,
            row_ptr: self.row_ptr.into_boxed_slice(),
            col_idx: self.col_idx.into_boxed_slice(),
            weights: self.weights.into_boxed_slice(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct BinaryRuBlocks {
    pub(crate) a: BinaryCsr,
    pub(crate) b: BinaryCsr,
    pub(crate) c: BinaryCsr,
    pub(crate) e: BinaryCsr,
    pub(crate) t_strict_lower: BinaryCsr,
    pub(crate) t_cols: Box<[u32]>,
    pub(crate) gap_cols: Box<[u32]>,
    pub(crate) info: Box<[usize]>,
}

impl BinaryRuBlocks {
    pub(crate) fn build_with_phi(
        graph: &TannerGraph,
        tri: Triangulation,
        info_set: &[usize],
        var_to_info_idx: &[u32],
    ) -> Result<(Self, BitMatrix), Error> {
        let n = graph.variable_count() as usize;
        let t = tri.t_rows.len();
        let g = tri.gap_cols.len();
        debug_assert!(t > 0 && g > 0);

        let mut var_to_gap_idx = alloc_vec_filled(n, u32::MAX)?;
        for (pos, &col) in tri.gap_cols.iter().enumerate() {
            var_to_gap_idx[col as usize] = u32::try_from(pos).expect("g fits u32");
        }

        let mut a_b = BinaryCsrBuilder::with_rows(t)?;
        let mut b_b = BinaryCsrBuilder::with_rows(t)?;
        let mut t_b = BinaryCsrBuilder::with_rows(t)?;

        for (k_idx, &row) in tri.t_rows.iter().enumerate() {
            if let Some(neighbors) = graph.check_neighbors(row) {
                for &var in neighbors {
                    let v_idx = var as usize;
                    let info_idx = var_to_info_idx[v_idx];
                    if info_idx != u32::MAX {
                        a_b.push_entry(info_idx);
                    } else if var_to_gap_idx[v_idx] != u32::MAX {
                        b_b.push_entry(var_to_gap_idx[v_idx]);
                    } else {
                        let t_idx = tri.col_to_t_idx[v_idx];
                        debug_assert!(t_idx != u32::MAX && (t_idx as usize) <= k_idx);
                        if (t_idx as usize) < k_idx {
                            t_b.push_entry(t_idx);
                        }
                    }
                }
            }
            a_b.finish_row()?;
            b_b.finish_row()?;
            t_b.finish_row()?;
        }

        let a = a_b.finish();
        let b = b_b.finish();
        let t_strict_lower = t_b.finish();

        let mut c_b = BinaryCsrBuilder::with_rows(g)?;
        let mut e_b = BinaryCsrBuilder::with_rows(g)?;
        let mut phi = BitMatrix::zeros(g, g).map_err(Error::from_gfm_capacity)?;

        for (i, &row) in tri.rem_rows.iter().enumerate() {
            if let Some(neighbors) = graph.check_neighbors(row) {
                for &var in neighbors {
                    let v_idx = var as usize;
                    let info_idx = var_to_info_idx[v_idx];
                    if info_idx != u32::MAX {
                        c_b.push_entry(info_idx);
                    } else if var_to_gap_idx[v_idx] != u32::MAX {
                        phi.set(i, var_to_gap_idx[v_idx] as usize, true);
                    } else {
                        let t_idx = tri.col_to_t_idx[v_idx];
                        debug_assert_ne!(t_idx, u32::MAX);
                        e_b.push_entry(t_idx);
                    }
                }
            }
            c_b.finish_row()?;
            e_b.finish_row()?;
        }

        let c = c_b.finish();
        let e = e_b.finish();

        // Phi = D - E * T^{-1} * B (in GF(2), subtraction is XOR).
        let mut y = alloc_vec_filled(t, false)?;
        for i in 0..g {
            y.fill(false);
            for &col in e.row(i) {
                y[col as usize] = true;
            }
            for k in (0..t).rev() {
                if !y[k] {
                    continue;
                }
                for &j in t_strict_lower.row(k) {
                    y[j as usize] ^= true;
                }
                for &col_g in b.row(k) {
                    let cur = phi.get(i, col_g as usize);
                    phi.set(i, col_g as usize, !cur);
                }
            }
        }

        let blocks = Self {
            a,
            b,
            c,
            e,
            t_strict_lower,
            t_cols: tri.t_cols.into_boxed_slice(),
            gap_cols: tri.gap_cols.into_boxed_slice(),
            info: info_set.to_vec().into_boxed_slice(),
        };
        Ok((blocks, phi))
    }

    pub(crate) fn forward_sub_t(&self, x: &mut [bool]) {
        forward_sub_t_binary(&self.t_strict_lower, x);
    }

    pub(crate) fn compute_a_y_b(
        &self,
        message: &[Elem<Gf1>],
        a: &mut [bool],
        y: &mut [bool],
        b: &mut [bool],
    ) {
        self.a.mul_elems_xor(message, a);
        y.copy_from_slice(a);
        self.forward_sub_t(y);
        self.e.mul_bools_xor(y, b);
        for (row, dst) in b.iter_mut().enumerate() {
            let mut c_val = false;
            for &col in self.c.row(row) {
                c_val ^= !message[col as usize].is_zero();
            }
            *dst ^= c_val;
        }
    }

    pub(crate) fn finish_p2_and_scatter(
        &self,
        message: &[Elem<Gf1>],
        a: &[bool],
        p1: &[bool],
        p2: &mut [bool],
        out: &mut [Elem<Gf1>],
    ) {
        self.b.mul_bools_xor(p1, p2);
        for (dst, &a_val) in p2.iter_mut().zip(a) {
            *dst ^= a_val;
        }
        self.forward_sub_t(p2);

        for (&coord, &sym) in self.info.iter().zip(message) {
            out[coord] = sym;
        }
        for (&coord, &bit) in self.gap_cols.iter().zip(p1) {
            out[coord as usize] = if bit {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            };
        }
        for (&coord, &bit) in self.t_cols.iter().zip(p2.iter()) {
            out[coord as usize] = if bit {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            };
        }
    }
}

pub(crate) fn forward_sub_t_binary(t_strict_lower: &BinaryCsr, x: &mut [bool]) {
    for row in 0..t_strict_lower.rows {
        let mut acc = x[row];
        for &col in t_strict_lower.row(row) {
            acc ^= x[col as usize];
        }
        x[row] = acc;
    }
}

pub(crate) fn forward_sub_t_weighted<F: FieldBuffer>(
    t_strict_lower: &WeightedCsr<F>,
    diag_inv: &[Elem<F>],
    x: &mut [Elem<F>],
) {
    for row in 0..t_strict_lower.rows {
        let (cols, ws) = t_strict_lower.row(row);
        let mut acc = x[row];
        for (&col, &w) in cols.iter().zip(ws) {
            let x_col = x[col as usize];
            if !x_col.is_zero() {
                acc = acc.sub(w.mul(x_col));
            }
        }
        x[row] = acc.mul(diag_inv[row]);
    }
}

#[derive(Clone)]
pub(crate) struct WeightedRuBlocks<F: FieldBuffer> {
    pub(crate) a: WeightedCsr<F>,
    pub(crate) b: WeightedCsr<F>,
    pub(crate) c: WeightedCsr<F>,
    pub(crate) e: WeightedCsr<F>,
    pub(crate) t_strict_lower: WeightedCsr<F>,
    pub(crate) diag_inv: Box<[Elem<F>]>,
    pub(crate) t_cols: Box<[u32]>,
    pub(crate) gap_cols: Box<[u32]>,
    pub(crate) info: Box<[usize]>,
}

impl<F: FieldBuffer> WeightedRuBlocks<F> {
    pub(crate) fn build_with_phi(
        wgraph: &WeightedTannerGraph<F>,
        tri: Triangulation,
        info_set: &[usize],
        var_to_info_idx: &[u32],
    ) -> Result<(Self, Matrix<F>), Error> {
        let topo = wgraph.topology();
        let n = topo.variable_count() as usize;
        let t = tri.t_rows.len();
        let g = tri.gap_cols.len();
        debug_assert!(t > 0 && g > 0);

        let mut var_to_gap_idx = alloc_vec_filled(n, u32::MAX)?;
        for (pos, &col) in tri.gap_cols.iter().enumerate() {
            var_to_gap_idx[col as usize] = u32::try_from(pos).expect("g fits u32");
        }

        let mut a_b = WeightedCsrBuilder::with_rows(t)?;
        let mut b_b = WeightedCsrBuilder::with_rows(t)?;
        let mut t_b = WeightedCsrBuilder::with_rows(t)?;
        let mut diag_inv = alloc_vec_filled(t, Elem::<F>::ZERO)?;

        for (k_idx, &row) in tri.t_rows.iter().enumerate() {
            let vars = topo.check_neighbors(row).expect("valid row");
            let weights = wgraph.check_weights(row).expect("valid row");
            for (&var, &w) in vars.iter().zip(weights) {
                let v_idx = var as usize;
                let info_idx = var_to_info_idx[v_idx];
                if info_idx != u32::MAX {
                    a_b.push_entry(info_idx, w.get());
                } else if var_to_gap_idx[v_idx] != u32::MAX {
                    b_b.push_entry(var_to_gap_idx[v_idx], w.get());
                } else {
                    let t_idx = tri.col_to_t_idx[v_idx];
                    debug_assert!(t_idx != u32::MAX && (t_idx as usize) <= k_idx);
                    if (t_idx as usize) == k_idx {
                        diag_inv[k_idx] = w.get().inv();
                    } else {
                        t_b.push_entry(t_idx, w.get());
                    }
                }
            }
            a_b.finish_row()?;
            b_b.finish_row()?;
            t_b.finish_row()?;
        }

        let a = a_b.finish();
        let b = b_b.finish();
        let t_strict_lower = t_b.finish();

        let mut c_b = WeightedCsrBuilder::with_rows(g)?;
        let mut e_b = WeightedCsrBuilder::with_rows(g)?;
        let mut phi = Matrix::<F>::zeros(g, g).map_err(Error::from_gfm_capacity)?;

        for (i, &row) in tri.rem_rows.iter().enumerate() {
            let vars = topo.check_neighbors(row).expect("valid row");
            let weights = wgraph.check_weights(row).expect("valid row");
            for (&var, &w) in vars.iter().zip(weights) {
                let v_idx = var as usize;
                let info_idx = var_to_info_idx[v_idx];
                if info_idx != u32::MAX {
                    c_b.push_entry(info_idx, w.get());
                } else if var_to_gap_idx[v_idx] != u32::MAX {
                    phi.set(i, var_to_gap_idx[v_idx] as usize, w.get());
                } else {
                    let t_idx = tri.col_to_t_idx[v_idx];
                    debug_assert_ne!(t_idx, u32::MAX);
                    e_b.push_entry(t_idx, w.get());
                }
            }
            c_b.finish_row()?;
            e_b.finish_row()?;
        }

        let c = c_b.finish();
        let e = e_b.finish();

        // Phi = D - E * T^{-1} * B.
        let mut y = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        for i in 0..g {
            y.fill(Elem::<F>::ZERO);
            let (e_cols, e_ws) = e.row(i);
            for (&col, &w) in e_cols.iter().zip(e_ws) {
                y[col as usize] = w;
            }
            for k in (0..t).rev() {
                let y_k = y[k];
                if y_k.is_zero() {
                    continue;
                }
                let scaled = y_k.mul(diag_inv[k]);
                let (t_cols, t_ws) = t_strict_lower.row(k);
                for (&j, &w_kj) in t_cols.iter().zip(t_ws) {
                    y[j as usize] = y[j as usize].sub(scaled.mul(w_kj));
                }
                let (b_cols, b_ws) = b.row(k);
                for (&col_g, &b_k) in b_cols.iter().zip(b_ws) {
                    let cur = phi.get(i, col_g as usize);
                    phi.set(i, col_g as usize, cur.sub(scaled.mul(b_k)));
                }
            }
        }

        let blocks = Self {
            a,
            b,
            c,
            e,
            t_strict_lower,
            diag_inv: diag_inv.into_boxed_slice(),
            t_cols: tri.t_cols.into_boxed_slice(),
            gap_cols: tri.gap_cols.into_boxed_slice(),
            info: info_set.to_vec().into_boxed_slice(),
        };
        Ok((blocks, phi))
    }

    pub(crate) fn forward_sub_t(&self, x: &mut [Elem<F>]) {
        forward_sub_t_weighted(&self.t_strict_lower, &self.diag_inv, x);
    }

    pub(crate) fn compute_a_y_b(
        &self,
        message: &[Elem<F>],
        a: &mut [Elem<F>],
        y: &mut [Elem<F>],
        b: &mut [Elem<F>],
    ) {
        self.a.mul_vec(message, a);
        y.copy_from_slice(a);
        self.forward_sub_t(y);
        self.e.mul_vec(y, b);
        for (row, dst) in b.iter_mut().enumerate() {
            let (c_cols, c_ws) = self.c.row(row);
            let mut c_val = Elem::<F>::ZERO;
            for (&col, &w) in c_cols.iter().zip(c_ws) {
                let m = message[col as usize];
                if !m.is_zero() {
                    c_val = c_val.add(w.mul(m));
                }
            }
            *dst = dst.sub(c_val);
        }
    }

    pub(crate) fn finish_p2_and_scatter(
        &self,
        message: &[Elem<F>],
        a: &[Elem<F>],
        p1: &[Elem<F>],
        p2: &mut [Elem<F>],
        out: &mut [Elem<F>],
    ) {
        self.b.mul_vec(p1, p2);
        for (dst, &a_val) in p2.iter_mut().zip(a) {
            *dst = a_val.add(*dst).neg();
        }
        self.forward_sub_t(p2);

        for (&coord, &sym) in self.info.iter().zip(message) {
            out[coord] = sym;
        }
        for (&coord, &sym) in self.gap_cols.iter().zip(p1) {
            out[coord as usize] = sym;
        }
        for (&coord, &sym) in self.t_cols.iter().zip(p2.iter()) {
            out[coord as usize] = sym;
        }
    }
}

#[derive(Clone)]
pub(crate) enum BinaryPhiSolver {
    Inverse(BitMatrix),
    Ple(BitPle),
}

#[derive(Clone)]
pub(crate) struct BinaryRu {
    pub(crate) blocks: BinaryRuBlocks,
    pub(crate) phi: BinaryPhiSolver,
}

pub(crate) struct BinaryRuWorkspace {
    pub(crate) a: Vec<bool>,
    pub(crate) y: Vec<bool>,
    pub(crate) b: Vec<bool>,
    pub(crate) p1: Vec<bool>,
    pub(crate) p2: Vec<bool>,
    pub(crate) b_packed: Vec<u8>,
    pub(crate) phi_rhs: Option<BitMatrix>,
    pub(crate) phi_sol: Option<BitMatrix>,
    pub(crate) solve_scratch: BitSolveScratch,
}

impl BinaryRuWorkspace {
    pub(crate) fn new_accumulator(t: usize, g: usize) -> Result<Self, Error> {
        let a = alloc_vec_filled(t, false)?;
        let y = if g > 0 {
            alloc_vec_filled(t, false)?
        } else {
            Vec::new()
        };
        let b = if g > 0 {
            alloc_vec_filled(g, false)?
        } else {
            Vec::new()
        };
        let p1 = if g > 0 {
            alloc_vec_filled(g, false)?
        } else {
            Vec::new()
        };
        let p2 = alloc_vec_filled(t, false)?;
        Ok(Self {
            a,
            y,
            b,
            p1,
            p2,
            b_packed: Vec::new(),
            phi_rhs: None,
            phi_sol: None,
            solve_scratch: BitSolveScratch::new(),
        })
    }

    pub(crate) fn new(t: usize, g: usize, phi_ple: Option<&BitPle>) -> Result<Self, Error> {
        let a = alloc_vec_filled(t, false)?;
        let y = alloc_vec_filled(t, false)?;
        let b = alloc_vec_filled(g, false)?;
        let p1 = alloc_vec_filled(g, false)?;
        let p2 = alloc_vec_filled(t, false)?;
        let (b_packed, phi_rhs, phi_sol, solve_scratch) = if let Some(ple) = phi_ple {
            let rhs = BitMatrix::zeros(g, 1).map_err(Error::from_gfm_capacity)?;
            let mut sol = BitMatrix::zeros(g, 1).map_err(Error::from_gfm_capacity)?;
            let mut scratch = BitSolveScratch::new();
            ple.solve_into(&rhs, &mut sol, &mut scratch)
                .expect("zero RHS on square full-rank Phi is consistent");
            (Vec::new(), Some(rhs), Some(sol), scratch)
        } else {
            let b_packed = alloc_vec_filled(fgf::ops::bits::bytes_for(g), 0u8)?;
            (b_packed, None, None, BitSolveScratch::new())
        };
        Ok(Self {
            a,
            y,
            b,
            p1,
            p2,
            b_packed,
            phi_rhs,
            phi_sol,
            solve_scratch,
        })
    }
}

impl BinaryRu {
    pub(crate) fn new(blocks: BinaryRuBlocks, phi: BitMatrix) -> Result<Self, Error> {
        let g = blocks.gap_cols.len();
        let mut ple_scratch = BitPleScratch::new();
        let ple = BitPle::decompose(phi, &mut ple_scratch);
        if ple.rank() < g {
            return Err(Error::Matrix(CodeError::NotInformationSet));
        }
        let phi = if g <= 64 {
            let mut phi_inv = BitMatrix::zeros(g, g).map_err(Error::from_gfm_capacity)?;
            ple.inverse_into(&mut phi_inv)
                .expect("full-rank g x g Phi is invertible");
            BinaryPhiSolver::Inverse(phi_inv)
        } else {
            BinaryPhiSolver::Ple(ple)
        };
        Ok(Self { blocks, phi })
    }

    #[inline]
    pub(crate) fn t_len(&self) -> usize {
        self.blocks.t_cols.len()
    }

    #[inline]
    pub(crate) fn g_len(&self) -> usize {
        self.blocks.gap_cols.len()
    }

    #[inline]
    pub(crate) fn ple(&self) -> Option<&BitPle> {
        match &self.phi {
            BinaryPhiSolver::Inverse(_) => None,
            BinaryPhiSolver::Ple(ple) => Some(ple),
        }
    }

    pub(crate) fn encode(
        &self,
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        ws: &mut BinaryRuWorkspace,
    ) {
        self.blocks
            .compute_a_y_b(message, &mut ws.a, &mut ws.y, &mut ws.b);
        let g = self.g_len();
        match &self.phi {
            BinaryPhiSolver::Inverse(phi_inv) => {
                ws.b_packed.fill(0);
                for (i, &bit) in ws.b.iter().enumerate() {
                    if bit {
                        ws.b_packed[i / 8] |= 1 << (i % 8);
                    }
                }
                for (i, dst) in ws.p1.iter_mut().enumerate() {
                    *dst = fgf::ops::bits::dot_product(phi_inv.row(i), &ws.b_packed, g).is_one();
                }
            }
            BinaryPhiSolver::Ple(ple) => {
                let rhs = ws.phi_rhs.as_mut().expect("RU workspace prepared for Ple");
                let sol = ws.phi_sol.as_mut().expect("RU workspace prepared for Ple");
                for (i, &bit) in ws.b.iter().enumerate() {
                    rhs.set(i, 0, bit);
                }
                ple.solve_into(rhs, sol, &mut ws.solve_scratch)
                    .expect("full-rank g x g Phi is consistent");
                for (i, dst) in ws.p1.iter_mut().enumerate() {
                    *dst = sol.get(i, 0);
                }
            }
        }
        self.blocks
            .finish_p2_and_scatter(message, &ws.a, &ws.p1, &mut ws.p2, out);
    }
}

#[derive(Clone)]
pub(crate) enum WeightedPhiSolver<F: FieldBuffer> {
    Inverse(Matrix<F>),
    Ple(Box<DensePle<F>>),
}

#[derive(Clone)]
pub(crate) struct WeightedRu<F: FieldBuffer> {
    pub(crate) blocks: WeightedRuBlocks<F>,
    pub(crate) phi: WeightedPhiSolver<F>,
}

pub(crate) struct WeightedRuWorkspace<F: FieldBuffer> {
    pub(crate) a: Vec<Elem<F>>,
    pub(crate) y: Vec<Elem<F>>,
    pub(crate) b: Vec<Elem<F>>,
    pub(crate) p1: Vec<Elem<F>>,
    pub(crate) p2: Vec<Elem<F>>,
    pub(crate) b_packed: Vec<u8>,
    pub(crate) phi_rhs: Option<Matrix<F>>,
    pub(crate) phi_sol: Option<Matrix<F>>,
    pub(crate) solve_scratch: DenseSolveScratch<F>,
}

impl<F: FieldBuffer> WeightedRuWorkspace<F> {
    pub(crate) fn new_accumulator(t: usize, g: usize) -> Result<Self, Error> {
        let a = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        let y = if g > 0 {
            alloc_vec_filled(t, Elem::<F>::ZERO)?
        } else {
            Vec::new()
        };
        let b = if g > 0 {
            alloc_vec_filled(g, Elem::<F>::ZERO)?
        } else {
            Vec::new()
        };
        let p1 = if g > 0 {
            alloc_vec_filled(g, Elem::<F>::ZERO)?
        } else {
            Vec::new()
        };
        let p2 = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        Ok(Self {
            a,
            y,
            b,
            p1,
            p2,
            b_packed: Vec::new(),
            phi_rhs: None,
            phi_sol: None,
            solve_scratch: DenseSolveScratch::<F>::new(),
        })
    }

    pub(crate) fn new(t: usize, g: usize, phi_ple: Option<&DensePle<F>>) -> Result<Self, Error> {
        let a = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        let y = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        let b = alloc_vec_filled(g, Elem::<F>::ZERO)?;
        let p1 = alloc_vec_filled(g, Elem::<F>::ZERO)?;
        let p2 = alloc_vec_filled(t, Elem::<F>::ZERO)?;
        let (b_packed, phi_rhs, phi_sol, solve_scratch) = if let Some(ple) = phi_ple {
            let rhs = Matrix::<F>::zeros(g, 1).map_err(Error::from_gfm_capacity)?;
            let mut sol = Matrix::<F>::zeros(g, 1).map_err(Error::from_gfm_capacity)?;
            let mut scratch = DenseSolveScratch::<F>::new();
            ple.solve_into(&rhs, &mut sol, &mut scratch)
                .expect("zero RHS on square full-rank Phi is consistent");
            (Vec::new(), Some(rhs), Some(sol), scratch)
        } else {
            let b_packed = alloc_vec_filled(g * F::BYTES, 0u8)?;
            (b_packed, None, None, DenseSolveScratch::<F>::new())
        };
        Ok(Self {
            a,
            y,
            b,
            p1,
            p2,
            b_packed,
            phi_rhs,
            phi_sol,
            solve_scratch,
        })
    }
}

impl<F: FieldBuffer> WeightedRu<F> {
    pub(crate) fn new(blocks: WeightedRuBlocks<F>, phi: Matrix<F>) -> Result<Self, Error> {
        let g = blocks.gap_cols.len();
        let ple = DensePle::decompose(phi);
        if ple.rank() < g {
            return Err(Error::Matrix(CodeError::NotInformationSet));
        }
        let phi = if g <= 64 {
            let mut phi_inv = Matrix::<F>::zeros(g, g).map_err(Error::from_gfm_capacity)?;
            ple.inverse_into(&mut phi_inv)
                .expect("full-rank g x g Phi is invertible");
            WeightedPhiSolver::Inverse(phi_inv)
        } else {
            WeightedPhiSolver::Ple(Box::new(ple))
        };
        Ok(Self { blocks, phi })
    }

    #[inline]
    pub(crate) fn t_len(&self) -> usize {
        self.blocks.t_cols.len()
    }

    #[inline]
    pub(crate) fn g_len(&self) -> usize {
        self.blocks.gap_cols.len()
    }

    #[inline]
    pub(crate) fn ple(&self) -> Option<&DensePle<F>> {
        match &self.phi {
            WeightedPhiSolver::Inverse(_) => None,
            WeightedPhiSolver::Ple(ple) => Some(ple.as_ref()),
        }
    }

    pub(crate) fn encode(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        ws: &mut WeightedRuWorkspace<F>,
    ) {
        self.blocks
            .compute_a_y_b(message, &mut ws.a, &mut ws.y, &mut ws.b);
        match &self.phi {
            WeightedPhiSolver::Inverse(phi_inv) => {
                for (lane, &elem) in ws.b_packed.chunks_exact_mut(F::BYTES).zip(&ws.b) {
                    F::encode(lane, elem);
                }
                for (i, dst) in ws.p1.iter_mut().enumerate() {
                    *dst = fgf::ops::dot_product::<F>(phi_inv.row(i), &ws.b_packed);
                }
            }
            WeightedPhiSolver::Ple(ple) => {
                let rhs = ws.phi_rhs.as_mut().expect("RU workspace prepared for Ple");
                let sol = ws.phi_sol.as_mut().expect("RU workspace prepared for Ple");
                for (i, &elem) in ws.b.iter().enumerate() {
                    rhs.set(i, 0, elem);
                }
                ple.solve_into(rhs, sol, &mut ws.solve_scratch)
                    .expect("full-rank g x g Phi is consistent");
                for (i, dst) in ws.p1.iter_mut().enumerate() {
                    *dst = sol.get(i, 0);
                }
            }
        }
        self.blocks
            .finish_p2_and_scatter(message, &ws.a, &ws.p1, &mut ws.p2, out);
    }
}
