use super::ru::{
    BinaryCsr, BinaryCsrBuilder, BinaryRuBlocks, BinaryRuWorkspace, Triangulation, WeightedCsr,
    WeightedCsrBuilder, WeightedRuBlocks, WeightedRuWorkspace, forward_sub_t_binary,
    forward_sub_t_weighted,
};
use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use fgf::{Elem, FieldBuffer, FieldElem};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::Gf1;

#[derive(Clone)]
pub(crate) enum BinaryAccumulator {
    PureTriangular {
        a: BinaryCsr,
        t_strict_lower: BinaryCsr,
        t_cols: Box<[u32]>,
        info: Box<[usize]>,
    },
    MonomialSchur {
        blocks: BinaryRuBlocks,
        col_of_row: Box<[u32]>,
    },
}

impl BinaryAccumulator {
    pub(crate) fn from_pure_triangular(
        graph: &TannerGraph,
        tri: Triangulation,
        info_set: &[usize],
        var_to_info_idx: &[u32],
    ) -> Result<Self, Error> {
        let t = tri.t_rows.len();
        debug_assert!(tri.gap_cols.is_empty());

        let mut a_b = BinaryCsrBuilder::with_rows(t)?;
        let mut t_b = BinaryCsrBuilder::with_rows(t)?;

        for (k_idx, &row) in tri.t_rows.iter().enumerate() {
            if let Some(neighbors) = graph.check_neighbors(row) {
                for &var in neighbors {
                    let v_idx = var as usize;
                    let info_idx = var_to_info_idx[v_idx];
                    if info_idx != u32::MAX {
                        a_b.push_entry(info_idx);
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
            t_b.finish_row()?;
        }

        Ok(Self::PureTriangular {
            a: a_b.finish(),
            t_strict_lower: t_b.finish(),
            t_cols: tri.t_cols.into_boxed_slice(),
            info: info_set.to_vec().into_boxed_slice(),
        })
    }

    /// Checks that every row and every column of `phi` has weight exactly 1.
    pub(crate) fn extract_monomial(phi: &BitMatrix) -> Result<Option<Box<[u32]>>, Error> {
        let g = phi.rows();
        debug_assert_eq!(g, phi.cols());
        let mut col_seen = alloc_vec_filled(g, false)?;
        let mut col_of_row = try_reserve_vec(g)?;

        for i in 0..g {
            let row_bytes = phi.row(i);
            if fgf::ops::bits::weight(row_bytes, g) != 1 {
                return Ok(None);
            }
            let (byte_idx, &byte) = row_bytes
                .iter()
                .enumerate()
                .find(|&(_, &b)| b != 0)
                .expect("weight 1 row has a nonzero byte");
            let col = byte_idx * 8 + byte.trailing_zeros() as usize;
            debug_assert!(col < g);
            if col_seen[col] {
                return Ok(None);
            }
            col_seen[col] = true;
            col_of_row.push(u32::try_from(col).expect("g fits u32"));
        }

        Ok(Some(col_of_row.into_boxed_slice()))
    }

    pub(crate) fn from_monomial(blocks: BinaryRuBlocks, col_of_row: Box<[u32]>) -> Self {
        Self::MonomialSchur { blocks, col_of_row }
    }

    #[inline]
    pub(crate) fn t_len(&self) -> usize {
        match self {
            Self::PureTriangular { t_cols, .. } => t_cols.len(),
            Self::MonomialSchur { blocks, .. } => blocks.t_cols.len(),
        }
    }

    #[inline]
    pub(crate) fn g_len(&self) -> usize {
        match self {
            Self::PureTriangular { .. } => 0,
            Self::MonomialSchur { blocks, .. } => blocks.gap_cols.len(),
        }
    }

    pub(crate) fn encode(
        &self,
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        ws: &mut BinaryRuWorkspace,
    ) {
        match self {
            Self::PureTriangular {
                a,
                t_strict_lower,
                t_cols,
                info,
            } => {
                a.mul_elems_xor(message, &mut ws.a);
                ws.p2.copy_from_slice(&ws.a);
                forward_sub_t_binary(t_strict_lower, &mut ws.p2);

                for (&coord, &sym) in info.iter().zip(message) {
                    out[coord] = sym;
                }
                for (&coord, &bit) in t_cols.iter().zip(ws.p2.iter()) {
                    out[coord as usize] = if bit {
                        Elem::<Gf1>::ONE
                    } else {
                        Elem::<Gf1>::ZERO
                    };
                }
            }
            Self::MonomialSchur { blocks, col_of_row } => {
                blocks.compute_a_y_b(message, &mut ws.a, &mut ws.y, &mut ws.b);
                for (&col, &b_bit) in col_of_row.iter().zip(&ws.b) {
                    ws.p1[col as usize] = b_bit;
                }
                blocks.finish_p2_and_scatter(message, &ws.a, &ws.p1, &mut ws.p2, out);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum WeightedAccumulator<F: FieldBuffer> {
    PureTriangular {
        a: WeightedCsr<F>,
        t_strict_lower: WeightedCsr<F>,
        diag_inv: Box<[Elem<F>]>,
        t_cols: Box<[u32]>,
        info: Box<[usize]>,
    },
    MonomialSchur {
        blocks: Box<[WeightedRuBlocks<F>]>,
        col_of_row: Box<[u32]>,
        row_inv: Box<[Elem<F>]>,
    },
}

pub(crate) type WeightedMonomial<F> = (Box<[u32]>, Box<[Elem<F>]>);

impl<F: FieldBuffer> WeightedAccumulator<F> {
    pub(crate) fn from_pure_triangular(
        wgraph: &WeightedTannerGraph<F>,
        tri: Triangulation,
        info_set: &[usize],
        var_to_info_idx: &[u32],
    ) -> Result<Self, Error> {
        let topo = wgraph.topology();
        let t = tri.t_rows.len();
        debug_assert!(tri.gap_cols.is_empty());

        let mut a_b = WeightedCsrBuilder::with_rows(t)?;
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
            t_b.finish_row()?;
        }

        Ok(Self::PureTriangular {
            a: a_b.finish(),
            t_strict_lower: t_b.finish(),
            diag_inv: diag_inv.into_boxed_slice(),
            t_cols: tri.t_cols.into_boxed_slice(),
            info: info_set.to_vec().into_boxed_slice(),
        })
    }

    /// Checks that every row and every column of `phi` has weight exactly 1,
    /// returning `(col_of_row, row_inv)` on success.
    pub(crate) fn extract_monomial(phi: &Matrix<F>) -> Result<Option<WeightedMonomial<F>>, Error> {
        let g = phi.rows();
        debug_assert_eq!(g, phi.cols());
        let mut col_seen = alloc_vec_filled(g, false)?;
        let mut col_of_row = try_reserve_vec(g)?;
        let mut row_inv = try_reserve_vec(g)?;

        for i in 0..g {
            let mut found: Option<(usize, Elem<F>)> = None;
            let mut multiple = false;
            for j in 0..g {
                let val = phi.get(i, j);
                if !val.is_zero() {
                    if found.is_some() {
                        multiple = true;
                        break;
                    }
                    found = Some((j, val));
                }
            }
            if multiple {
                return Ok(None);
            }
            let Some((col, val)) = found else {
                return Ok(None);
            };
            if col_seen[col] {
                return Ok(None);
            }
            col_seen[col] = true;
            col_of_row.push(u32::try_from(col).expect("g fits u32"));
            row_inv.push(val.inv());
        }

        Ok(Some((
            col_of_row.into_boxed_slice(),
            row_inv.into_boxed_slice(),
        )))
    }

    pub(crate) fn from_monomial(
        blocks: WeightedRuBlocks<F>,
        col_of_row: Box<[u32]>,
        row_inv: Box<[Elem<F>]>,
    ) -> Result<Self, Error> {
        let mut boxed = try_reserve_vec(1)?;
        boxed.push(blocks);
        Ok(Self::MonomialSchur {
            blocks: boxed.into_boxed_slice(),
            col_of_row,
            row_inv,
        })
    }

    #[inline]
    pub(crate) fn t_len(&self) -> usize {
        match self {
            Self::PureTriangular { t_cols, .. } => t_cols.len(),
            Self::MonomialSchur { blocks, .. } => blocks[0].t_cols.len(),
        }
    }

    #[inline]
    pub(crate) fn g_len(&self) -> usize {
        match self {
            Self::PureTriangular { .. } => 0,
            Self::MonomialSchur { blocks, .. } => blocks[0].gap_cols.len(),
        }
    }

    pub(crate) fn encode(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        ws: &mut WeightedRuWorkspace<F>,
    ) {
        match self {
            Self::PureTriangular {
                a,
                t_strict_lower,
                diag_inv,
                t_cols,
                info,
            } => {
                a.mul_vec(message, &mut ws.a);
                for (dst, &val) in ws.p2.iter_mut().zip(&ws.a) {
                    *dst = val.neg();
                }
                forward_sub_t_weighted(t_strict_lower, diag_inv, &mut ws.p2);

                for (&coord, &sym) in info.iter().zip(message) {
                    out[coord] = sym;
                }
                for (&coord, &sym) in t_cols.iter().zip(ws.p2.iter()) {
                    out[coord as usize] = sym;
                }
            }
            Self::MonomialSchur {
                blocks,
                col_of_row,
                row_inv,
            } => {
                blocks[0].compute_a_y_b(message, &mut ws.a, &mut ws.y, &mut ws.b);
                for ((&col, &inv), &b_val) in col_of_row.iter().zip(row_inv.iter()).zip(&ws.b) {
                    ws.p1[col as usize] = b_val.mul(inv);
                }
                blocks[0].finish_p2_and_scatter(message, &ws.a, &ws.p1, &mut ws.p2, out);
            }
        }
    }
}
