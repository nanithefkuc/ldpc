use crate::alloc_util::try_reserve_vec;
use crate::code::{BinaryCode, WeightedCode};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use fgf::{Field, FieldElem};
use fgraph::GraphError;
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProtographEdge<W> {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) shift: u32,
    pub(super) weight: W,
}

#[derive(Clone, Copy)]
pub(super) struct SectionBaseEdge<W> {
    pub(super) base_row: usize,
    pub(super) var_block: usize,
    pub(super) shift: u32,
    pub(super) weight: W,
}

pub(super) trait LiftWeight: Copy {
    fn reduce_run(run: &[(u32, Self)]) -> Option<Self>;
}

impl LiftWeight for () {
    #[inline]
    fn reduce_run(run: &[(u32, Self)]) -> Option<Self> {
        if run.len() & 1 == 1 { Some(()) } else { None }
    }
}

impl<F: Field> LiftWeight for Weighted<F> {
    #[inline]
    fn reduce_run(run: &[(u32, Self)]) -> Option<Self> {
        let mut acc = run[0].1.get();
        for &(_, w) in &run[1..] {
            acc = acc.add(w.get());
        }
        Weighted::new(acc)
    }
}

pub(super) struct LiftedCsrBuilder<W> {
    active_offsets: Vec<usize>,
    active_vars: Vec<u32>,
    active_weights: Vec<W>,
    mapping: Vec<u32>,
    row_buf: Vec<(u32, W)>,
}

impl<W: LiftWeight> LiftedCsrBuilder<W> {
    pub(super) fn new() -> Self {
        Self {
            active_offsets: vec![0],
            active_vars: Vec::new(),
            active_weights: Vec::new(),
            mapping: Vec::new(),
            row_buf: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn active_check_count_u32(&self) -> u32 {
        u32::try_from(self.active_offsets.len() - 1).expect("active check count fits u32")
    }

    pub(super) fn emit_section(
        &mut self,
        section_idx: usize,
        base_rows: usize,
        lift: usize,
        section_edges: &mut [SectionBaseEdge<W>],
    ) -> Result<(), Error> {
        if section_edges.is_empty() || base_rows == 0 {
            return Ok(());
        }
        section_edges.sort_unstable_by_key(|e| e.base_row);
        let lift_u32 = u32::try_from(lift).expect("validated lift fits u32");
        let section_row_base = section_idx * base_rows * lift;

        let mut start = 0usize;
        while start < section_edges.len() {
            let base_row = section_edges[start].base_row;
            let mut end = start + 1;
            while end < section_edges.len() && section_edges[end].base_row == base_row {
                end += 1;
            }
            let group = &section_edges[start..end];
            let group_logical_base = section_row_base + base_row * lift;
            reserve_vec(&mut self.row_buf, group.len())?;

            for phase in 0..lift_u32 {
                reserve_vec(&mut self.active_vars, group.len())?;
                reserve_vec(&mut self.active_weights, group.len())?;
                reserve_vec(&mut self.active_offsets, 1)?;
                reserve_vec(&mut self.mapping, 1)?;

                self.row_buf.clear();
                for edge in group {
                    let rem = lift_u32 - edge.shift;
                    let shifted = if phase < rem {
                        phase + edge.shift
                    } else {
                        phase - rem
                    };
                    let var_block_u32 =
                        u32::try_from(edge.var_block).expect("validated var_block fits u32");
                    let col = var_block_u32 * lift_u32 + shifted;
                    self.row_buf.push((col, edge.weight));
                }
                self.row_buf.sort_unstable_by_key(|&(col, _)| col);

                let row_out_start = self.active_vars.len();
                let mut run_start = 0usize;
                while run_start < self.row_buf.len() {
                    let col = self.row_buf[run_start].0;
                    let mut run_end = run_start + 1;
                    while run_end < self.row_buf.len() && self.row_buf[run_end].0 == col {
                        run_end += 1;
                    }
                    if let Some(weight) = W::reduce_run(&self.row_buf[run_start..run_end]) {
                        self.active_vars.push(col);
                        self.active_weights.push(weight);
                    }
                    run_start = run_end;
                }

                if self.active_vars.len() > row_out_start {
                    self.active_offsets.push(self.active_vars.len());
                    let logical_row = group_logical_base + phase as usize;
                    self.mapping
                        .push(u32::try_from(logical_row).expect("validated logical row fits u32"));
                }
            }
            start = end;
        }
        Ok(())
    }

    fn active_to_logical(self_mapping: Vec<u32>, logical_checks: usize) -> Option<Box<[u32]>> {
        if self_mapping.len() < logical_checks {
            Some(self_mapping.into_boxed_slice())
        } else {
            None
        }
    }
}

impl LiftedCsrBuilder<()> {
    pub(super) fn into_binary(
        self,
        variables: u32,
        logical_checks: usize,
    ) -> Result<BinaryCode, Error> {
        let _ = u32::try_from(self.active_vars.len()).map_err(|_| Error::Capacity {
            rows: logical_checks,
            cols: variables as usize,
        })?;
        let graph = TannerGraph::from_csr(variables, &self.active_offsets, &self.active_vars)?;
        let active_to_logical = Self::active_to_logical(self.mapping, logical_checks);
        Ok(BinaryCode::from_graph_with_mapping(
            graph,
            logical_checks,
            active_to_logical,
        ))
    }
}

impl<F: Field> LiftedCsrBuilder<Weighted<F>> {
    pub(super) fn into_weighted(
        self,
        variables: u32,
        logical_checks: usize,
    ) -> Result<WeightedCode<F>, Error> {
        let _ = u32::try_from(self.active_vars.len()).map_err(|_| Error::Capacity {
            rows: logical_checks,
            cols: variables as usize,
        })?;
        let graph = WeightedTannerGraph::from_csr(
            variables,
            &self.active_offsets,
            &self.active_vars,
            &self.active_weights,
        )?;
        let active_to_logical = Self::active_to_logical(self.mapping, logical_checks);
        Ok(WeightedCode::from_graph_with_mapping(
            graph,
            logical_checks,
            active_to_logical,
        ))
    }
}

#[inline]
fn reserve_vec<T>(vec: &mut Vec<T>, additional: usize) -> Result<(), Error> {
    vec.try_reserve(additional).map_err(|_| Error::Allocation {
        bytes: additional.saturating_mul(core::mem::size_of::<T>()),
    })
}

pub(super) fn validate_edge_shifts<W>(
    edges: &[ProtographEdge<W>],
    lift: usize,
) -> Result<(), Error> {
    for edge in edges {
        if (edge.shift as usize) >= lift {
            return Err(Error::InvalidShift {
                shift: i32::try_from(edge.shift).unwrap_or(i32::MAX),
                lift,
            });
        }
    }
    Ok(())
}

/// Base protograph for quasi-cyclic (QC) lifting and spatial coupling.
///
/// `W` is `()` for binary protographs or [`Weighted<F>`](fgraph::weight::Weighted)
/// for non-binary weighted protographs. Multi-edges sharing the same base
/// `(row, col)` coordinates are retained and combined algebraically during
/// lifting or coupling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Protograph<W> {
    base_rows: usize,
    base_cols: usize,
    edges: Box<[ProtographEdge<W>]>,
}

impl<W> Protograph<W> {
    /// Number of base check rows in this protograph.
    #[inline]
    #[must_use]
    pub const fn base_rows(&self) -> usize {
        self.base_rows
    }

    /// Number of base variable columns in this protograph.
    #[inline]
    #[must_use]
    pub const fn base_cols(&self) -> usize {
        self.base_cols
    }

    /// Number of protograph edges (counting multi-edges separately).
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub(super) fn edges(&self) -> &[ProtographEdge<W>] {
        &self.edges
    }
}

impl Protograph<()> {
    /// Constructs a binary protograph from a dense row-major shift matrix.
    ///
    /// Entries equal to `-1` represent absent edges, entries `>= 0` specify
    /// non-negative circulant shifts, and entries `< -1` are rejected with
    /// [`Error::InvalidShift`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `base_rows * base_cols` overflows `usize`,
    /// [`Error::Allocation`] if storage reservation fails, or
    /// [`Error::InvalidShift`] (`lift: 0`) if any entry is strictly less than `-1`.
    ///
    /// # Panics
    ///
    /// Panics if `shifts.len() != base_rows * base_cols`.
    #[track_caller]
    pub fn from_shift_matrix(
        base_rows: usize,
        base_cols: usize,
        shifts: &[i32],
    ) -> Result<Self, Error> {
        let expected = base_rows.checked_mul(base_cols).ok_or(Error::Capacity {
            rows: base_rows,
            cols: base_cols,
        })?;
        assert_eq!(
            shifts.len(),
            expected,
            "Protograph::from_shift_matrix: shifts length {} does not match {base_rows}x{base_cols}",
            shifts.len()
        );

        let mut edge_count = 0usize;
        for &shift in shifts {
            if shift == -1 {
                continue;
            }
            if shift < -1 {
                return Err(Error::InvalidShift { shift, lift: 0 });
            }
            edge_count += 1;
        }

        let mut edges = try_reserve_vec::<ProtographEdge<()>>(edge_count)?;
        if base_cols > 0 {
            for (row, row_shifts) in shifts.chunks_exact(base_cols).enumerate() {
                for (col, &shift) in row_shifts.iter().enumerate() {
                    if shift >= 0 {
                        edges.push(ProtographEdge {
                            row,
                            col,
                            shift: u32::try_from(shift).expect("non-negative shift"),
                            weight: (),
                        });
                    }
                }
            }
        }
        Ok(Self {
            base_rows,
            base_cols,
            edges: edges.into_boxed_slice(),
        })
    }

    /// Constructs a binary protograph from `(base_row, base_col, shift)` entries,
    /// permitting parallel multi-edges.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Graph`] (`CheckOutOfRange` or `CsrColumnOutOfRange`) if
    /// any entry references an out-of-range base row or column, or
    /// [`Error::Allocation`] if edge reservation fails.
    pub fn from_entries(
        base_rows: usize,
        base_cols: usize,
        entries: &[(usize, usize, u32)],
    ) -> Result<Self, Error> {
        build_from_entries(base_rows, base_cols, entries, |&(row, col, shift)| {
            (row, col, shift, ())
        })
    }

    /// Lifts this binary protograph by circulant factor `lift` (`Z >= 1`).
    ///
    /// Uses the orientation `H[a*Z + i, b*Z + ((i + s) % Z)] += 1`, XOR-combining
    /// colliding incidences mod 2 and omitting any resulting zero rows from the
    /// operational `TannerGraph` while preserving `logical_check_count`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLift`] when `lift == 0`, [`Error::Capacity`] if
    /// lifted dimensions exceed `u32`, [`Error::InvalidShift`] if any shift is
    /// `>= lift`, or [`Error::Allocation`] / [`Error::Graph`] on storage failure.
    pub fn lift_binary(&self, lift: usize) -> Result<BinaryCode, Error> {
        let (builder, cols_u32, rows) = lift_to_builder(self, lift)?;
        builder.into_binary(cols_u32, rows)
    }
}

impl<F: Field> Protograph<Weighted<F>> {
    /// Constructs a weighted protograph from `(base_row, base_col, shift, weight)`
    /// entries over `F`, permitting parallel multi-edges.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Graph`] (`CheckOutOfRange` or `CsrColumnOutOfRange`) if
    /// any entry references an out-of-range base row or column, or
    /// [`Error::Allocation`] if edge reservation fails.
    pub fn from_weighted_entries(
        base_rows: usize,
        base_cols: usize,
        entries: &[(usize, usize, u32, Weighted<F>)],
    ) -> Result<Self, Error> {
        build_from_entries(
            base_rows,
            base_cols,
            entries,
            |&(row, col, shift, weight)| (row, col, shift, weight),
        )
    }

    /// Lifts this weighted protograph by circulant factor `lift` (`Z >= 1`).
    ///
    /// Uses the orientation `H[a*Z + i, b*Z + ((i + s) % Z)] += h`, summing
    /// colliding incidences in `F`, dropping zero sums, and omitting empty
    /// logical rows from the operational graph while preserving
    /// `logical_check_count`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLift`] when `lift == 0`, [`Error::Capacity`] if
    /// lifted dimensions exceed `u32`, [`Error::InvalidShift`] if any shift is
    /// `>= lift`, or [`Error::Allocation`] / [`Error::Graph`] on storage failure.
    pub fn lift_weighted(&self, lift: usize) -> Result<WeightedCode<F>, Error> {
        let (builder, cols_u32, rows) = lift_to_builder(self, lift)?;
        builder.into_weighted(cols_u32, rows)
    }
}

fn build_from_entries<W, T, FMap>(
    base_rows: usize,
    base_cols: usize,
    entries: &[T],
    mut map: FMap,
) -> Result<Protograph<W>, Error>
where
    FMap: FnMut(&T) -> (usize, usize, u32, W),
{
    let mut edges = try_reserve_vec::<ProtographEdge<W>>(entries.len())?;
    for entry in entries {
        let (row, col, shift, weight) = map(entry);
        if row >= base_rows {
            return Err(Error::Graph(GraphError::CheckOutOfRange {
                check: row as u64,
                rows: base_rows as u64,
            }));
        }
        if col >= base_cols {
            return Err(Error::Graph(GraphError::CsrColumnOutOfRange {
                row,
                column: col as u64,
                columns: base_cols as u64,
            }));
        }
        edges.push(ProtographEdge {
            row,
            col,
            shift,
            weight,
        });
    }
    Ok(Protograph {
        base_rows,
        base_cols,
        edges: edges.into_boxed_slice(),
    })
}

fn lift_to_builder<W: LiftWeight>(
    proto: &Protograph<W>,
    lift: usize,
) -> Result<(LiftedCsrBuilder<W>, u32, usize), Error> {
    if lift == 0 {
        return Err(Error::InvalidLift { lift });
    }
    let rows = proto.base_rows.checked_mul(lift).ok_or(Error::Capacity {
        rows: proto.base_rows,
        cols: proto.base_cols,
    })?;
    let cols = proto.base_cols.checked_mul(lift).ok_or(Error::Capacity {
        rows: proto.base_rows,
        cols: proto.base_cols,
    })?;
    let cols_u32 = u32::try_from(cols).map_err(|_| Error::Capacity { rows, cols })?;
    if u32::try_from(rows).is_err() {
        return Err(Error::Capacity { rows, cols });
    }
    validate_edge_shifts(&proto.edges, lift)?;

    let mut builder = LiftedCsrBuilder::new();
    let mut section_edges = try_reserve_vec::<SectionBaseEdge<W>>(proto.edges.len())?;
    for &edge in &proto.edges {
        section_edges.push(SectionBaseEdge {
            base_row: edge.row,
            var_block: edge.col,
            shift: edge.shift,
            weight: edge.weight,
        });
    }
    builder.emit_section(0, proto.base_rows, lift, &mut section_edges)?;
    Ok((builder, cols_u32, rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FiniteField};
    use gfm::bits::BitMatrix;
    use gfm::dense::Matrix;

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn shift_matrix_and_orientation_match_definition() {
        // 1x2 protograph with shifts [1, 2], Z = 4.
        let proto = Protograph::<()>::from_shift_matrix(1, 2, &[1, 2]).unwrap();
        assert_eq!(proto.base_rows(), 1);
        assert_eq!(proto.base_cols(), 2);
        assert_eq!(proto.edge_count(), 2);

        let code = proto.lift_binary(4).unwrap();
        assert_eq!(code.variable_count(), 8);
        assert_eq!(code.logical_check_count(), 4);
        assert_eq!(code.active_check_count(), 4);
        assert!(code.active_to_logical().is_none());

        let mut expected = BitMatrix::zeros(4, 8).unwrap();
        for i in 0..4 {
            expected.set(i, (i + 1) % 4, true);
            expected.set(i, 4 + ((i + 2) % 4), true);
        }
        assert_eq!(code.to_bit_matrix().unwrap(), expected);

        let from_ent = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 2)]).unwrap();
        assert_eq!(proto, from_ent);
    }

    #[test]
    fn binary_cancellations_and_empty_rows_preserve_logical_checks() {
        // Row 0: two identical shift-1 multi-edges -> complete cancellation!
        // Row 1: absent (all-zero base row).
        // Row 2: col 0 has three edges (shifts 0, 0, 2) -> two cancel, leaving shift 2.
        let proto = Protograph::<()>::from_entries(
            3,
            2,
            &[(0, 0, 1), (0, 0, 1), (2, 0, 0), (2, 0, 0), (2, 0, 2)],
        )
        .unwrap();
        assert_eq!(proto.edge_count(), 5);

        let code = proto.lift_binary(3).unwrap();
        assert_eq!(code.logical_check_count(), 9);
        assert_eq!(code.active_check_count(), 3);
        assert_eq!(code.active_to_logical(), Some(&[6u32, 7, 8][..]));

        let h = code.to_bit_matrix().unwrap();
        for i in 0..6 {
            for col in 0..6 {
                assert!(!h.get(i, col));
            }
        }
        for i in 0..3 {
            assert!(h.get(6 + i, (i + 2) % 3));
        }
    }

    #[test]
    fn weighted_cancellations_and_sums_work_in_char2_and_odd_prime() {
        // GF(256): w + w = 0 drops entry; w1 + w2 combines.
        let w1 = Weighted::new(Elem::<Gf256>::from_raw(0x13)).unwrap();
        let w2 = Weighted::new(Elem::<Gf256>::from_raw(0x27)).unwrap();
        let proto256 = Protograph::<Weighted<Gf256>>::from_weighted_entries(
            2,
            2,
            &[
                (0, 0, 1, w1),
                (0, 0, 1, w1),
                (1, 0, 0, w1),
                (1, 0, 0, w2),
                (1, 1, 2, w2),
            ],
        )
        .unwrap();
        let code256 = proto256.lift_weighted(3).unwrap();
        assert_eq!(code256.logical_check_count(), 6);
        assert_eq!(code256.active_check_count(), 3);
        assert_eq!(code256.active_to_logical(), Some(&[3u32, 4, 5][..]));
        let dense256 = code256.to_dense().unwrap();
        let sum256 = w1.get().add(w2.get());
        for i in 0..3 {
            assert_eq!(dense256.get(i, i), Elem::<Gf256>::ZERO);
            assert_eq!(dense256.get(3 + i, i), sum256);
            assert_eq!(dense256.get(3 + i, 3 + ((i + 2) % 3)), w2.get());
        }

        // Mersenne31: a + (-a) = 0 cancels; a + a = 2a stays.
        let a = Elem::<Mersenne31>::from_raw(5);
        let neg_a = a.neg();
        let wa = Weighted::new(a).unwrap();
        let wneg = Weighted::new(neg_a).unwrap();
        let proto_m31 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
            2,
            2,
            &[(0, 1, 0, wa), (0, 1, 0, wneg), (1, 0, 1, wa), (1, 0, 1, wa)],
        )
        .unwrap();
        let code_m31 = proto_m31.lift_weighted(2).unwrap();
        assert_eq!(code_m31.logical_check_count(), 4);
        assert_eq!(code_m31.active_check_count(), 2);
        let mut expected_m31 = Matrix::<Mersenne31>::zeros(4, 4).unwrap();
        let two_a = a.add(a);
        expected_m31.set(2, 1, two_a);
        expected_m31.set(3, 0, two_a);
        assert_eq!(code_m31.to_dense().unwrap(), expected_m31);
    }

    #[test]
    fn degenerate_and_error_cases() {
        // Zero rows / zero cols.
        let p00 = Protograph::<()>::from_shift_matrix(0, 0, &[]).unwrap();
        let c00 = p00.lift_binary(3).unwrap();
        assert_eq!(c00.variable_count(), 0);
        assert_eq!(c00.logical_check_count(), 0);
        assert!(c00.active_to_logical().is_none());

        let p30 = Protograph::<()>::from_shift_matrix(3, 0, &[]).unwrap();
        let c30 = p30.lift_binary(2).unwrap();
        assert_eq!(c30.variable_count(), 0);
        assert_eq!(c30.logical_check_count(), 6);
        assert_eq!(c30.active_check_count(), 0);
        assert_eq!(c30.active_to_logical(), Some(&[][..]));

        // Shift matrix validation errors.
        assert_eq!(
            Protograph::<()>::from_shift_matrix(usize::MAX, 2, &[]),
            Err(Error::Capacity {
                rows: usize::MAX,
                cols: 2
            })
        );
        assert_eq!(
            Protograph::<()>::from_shift_matrix(2, 2, &[0, -2, -1, 1]),
            Err(Error::InvalidShift { shift: -2, lift: 0 })
        );

        // Entry bounds errors.
        assert_eq!(
            Protograph::<()>::from_entries(2, 3, &[(2, 0, 0)]),
            Err(Error::Graph(GraphError::CheckOutOfRange {
                check: 2,
                rows: 2
            }))
        );
        assert_eq!(
            Protograph::<()>::from_entries(2, 3, &[(1, 3, 0)]),
            Err(Error::Graph(GraphError::CsrColumnOutOfRange {
                row: 1,
                column: 3,
                columns: 3
            }))
        );

        // Lifting validation errors.
        let p = Protograph::<()>::from_shift_matrix(1, 2, &[-1, 3]).unwrap();
        assert_eq!(p.lift_binary(0), Err(Error::InvalidLift { lift: 0 }));
        assert_eq!(
            p.lift_binary(3),
            Err(Error::InvalidShift { shift: 3, lift: 3 })
        );
        assert_eq!(
            p.lift_binary(usize::MAX),
            Err(Error::Capacity { rows: 1, cols: 2 })
        );
        let half_u32 = (u32::MAX as usize / 2) + 1;
        let big_rows = Protograph::<()>::from_entries(2, 1, &[]).unwrap();
        let res_rows = big_rows.lift_binary(half_u32);
        assert!(matches!(res_rows, Err(Error::Capacity { .. })));
        let big_cols = Protograph::<()>::from_entries(1, 2, &[]).unwrap();
        let res_cols = big_cols.lift_binary(half_u32);
        assert!(matches!(res_cols, Err(Error::Capacity { .. })));
        let big_empty = Protograph::<()>::from_entries(1, usize::MAX, &[]).unwrap();
        assert_eq!(
            big_empty.lift_binary(2),
            Err(Error::Capacity {
                rows: 1,
                cols: usize::MAX
            })
        );
    }

    #[test]
    #[should_panic(expected = "Protograph::from_shift_matrix: shifts length 3 does not match 2x2")]
    fn shift_matrix_panics_on_length_mismatch() {
        let _ = Protograph::<()>::from_shift_matrix(2, 2, &[0, 1, 2]);
    }
}
