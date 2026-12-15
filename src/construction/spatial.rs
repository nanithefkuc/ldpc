use super::protograph::{
    LiftWeight, LiftedCsrBuilder, Protograph, SectionBaseEdge, validate_edge_shifts,
};
use crate::alloc_util::try_reserve_vec;
use crate::code::{
    BinaryCode, BinaryPresentation, Certified, WeightedCode, WeightedPresentation, private,
};
use crate::error::Error;
use alloc::boxed::Box;
use core::ops::Range;
use fgf::{Field, FieldBuffer};
use fgraph::weight::Weighted;
use linear_code::code::{Code, Membership, Symbol, Syndrome};

/// Boundary condition for spatially-coupled protograph ensembles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CouplingBoundary {
    /// Open-ended coupled chain with `length + memory` check sections.
    Terminated,
    /// Circular wrap-around coupled chain with `length` check sections.
    TailBiting,
}

/// Spatially-coupled LDPC code wrapping its expanded mother presentation `C`
/// together with section geometry and per-section active-check offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpatialCode<C> {
    inner: C,
    length: usize,
    memory: usize,
    lift: usize,
    base_rows: usize,
    base_cols: usize,
    boundary: CouplingBoundary,
    section_active_offsets: Box<[u32]>,
}

struct SpatialPlan {
    length: usize,
    memory: usize,
    base_rows: usize,
    base_cols: usize,
    check_sections: usize,
    total_logical_checks: usize,
    total_vars_u32: u32,
    max_section_edges: usize,
}

struct CoupledSetup<W> {
    plan: SpatialPlan,
    builder: LiftedCsrBuilder<W>,
    section_active_offsets: Box<[u32]>,
}

impl SpatialCode<BinaryCode> {
    /// Couples binary component protographs `[B_0, ..., B_mu]` across
    /// `length` variable sections with circulant lifting factor `lift`.
    ///
    /// Check section `s` receives contributions from component `B_j` acting on
    /// variable section `t` whenever `s = t + j` ([`CouplingBoundary::Terminated`])
    /// or `s = (t + j) mod length` ([`CouplingBoundary::TailBiting`]), summing
    /// colliding incidences mod 2 and omitting zero rows while preserving
    /// `logical_check_count`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCoupling`] if `components` is empty, `length == 0`,
    /// or component base dimensions disagree; [`Error::InvalidLift`] if
    /// `lift == 0`; [`Error::InvalidShift`] if any shift is `>= lift`;
    /// [`Error::Capacity`] if total coupled dimensions exceed `u32`; or
    /// [`Error::Allocation`] / [`Error::Graph`] on storage failure.
    pub fn couple_binary(
        components: &[Protograph<()>],
        length: usize,
        lift: usize,
        boundary: CouplingBoundary,
    ) -> Result<Self, Error> {
        let CoupledSetup {
            plan,
            builder,
            section_active_offsets,
        } = couple_builder(components, length, lift, boundary)?;
        let inner = builder.into_binary(plan.total_vars_u32, plan.total_logical_checks)?;
        Ok(Self {
            inner,
            length: plan.length,
            memory: plan.memory,
            lift,
            base_rows: plan.base_rows,
            base_cols: plan.base_cols,
            boundary,
            section_active_offsets,
        })
    }

    /// Algebraically certifies exact rank and dimension for this binary
    /// spatially-coupled code while preserving its section metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if certification
    /// storage cannot be represented or reserved.
    pub fn certify(&self) -> Result<Certified<Self>, Error> {
        let cert = self.inner.certify()?;
        certify_spatial_from_inner(self, &cert)
    }
}

impl<F: Field> SpatialCode<WeightedCode<F>> {
    /// Couples weighted component protographs `[B_0, ..., B_mu]` over `F`
    /// across `length` variable sections with circulant lifting factor `lift`.
    ///
    /// Colliding incidences (including wrap-around collisions when
    /// `length <= memory` under [`CouplingBoundary::TailBiting`]) are summed in
    /// `F`, dropping zero sums and omitting empty logical rows while preserving
    /// `logical_check_count`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCoupling`] if `components` is empty, `length == 0`,
    /// or component base dimensions disagree; [`Error::InvalidLift`] if
    /// `lift == 0`; [`Error::InvalidShift`] if any shift is `>= lift`;
    /// [`Error::Capacity`] if total coupled dimensions exceed `u32`; or
    /// [`Error::Allocation`] / [`Error::Graph`] on storage failure.
    pub fn couple_weighted(
        components: &[Protograph<Weighted<F>>],
        length: usize,
        lift: usize,
        boundary: CouplingBoundary,
    ) -> Result<Self, Error> {
        let CoupledSetup {
            plan,
            builder,
            section_active_offsets,
        } = couple_builder(components, length, lift, boundary)?;
        let inner = builder.into_weighted(plan.total_vars_u32, plan.total_logical_checks)?;
        Ok(Self {
            inner,
            length: plan.length,
            memory: plan.memory,
            lift,
            base_rows: plan.base_rows,
            base_cols: plan.base_cols,
            boundary,
            section_active_offsets,
        })
    }
}

impl<F: FieldBuffer> SpatialCode<WeightedCode<F>> {
    /// Algebraically certifies exact rank and dimension for this weighted
    /// spatially-coupled code while preserving its section metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if certification
    /// storage cannot be represented or reserved.
    pub fn certify(&self) -> Result<Certified<Self>, Error> {
        let cert = self.inner.certify()?;
        certify_spatial_from_inner(self, &cert)
    }
}

impl<C> SpatialCode<C> {
    /// Borrows the expanded mother code presentation.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &C {
        &self.inner
    }

    /// Consumes the spatial wrapper, returning the underlying mother presentation.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> C {
        self.inner
    }

    /// Coupling chain length `L` (number of variable sections).
    #[inline]
    #[must_use]
    pub const fn coupling_length(&self) -> usize {
        self.length
    }

    /// Coupling memory `mu = components.len() - 1`.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> usize {
        self.memory
    }

    /// Circulant lifting factor `Z`.
    #[inline]
    #[must_use]
    pub const fn lift(&self) -> usize {
        self.lift
    }

    /// Base check-row count `m_b` of each component protograph.
    #[inline]
    #[must_use]
    pub const fn base_rows(&self) -> usize {
        self.base_rows
    }

    /// Base variable-column count `n_b` of each component protograph.
    #[inline]
    #[must_use]
    pub const fn base_cols(&self) -> usize {
        self.base_cols
    }

    /// Number of variable coordinates (`base_cols * lift`) per variable section.
    #[inline]
    #[must_use]
    pub const fn section_variables(&self) -> usize {
        self.base_cols * self.lift
    }

    /// Number of logical parity checks (`base_rows * lift`) per check section.
    #[inline]
    #[must_use]
    pub const fn section_checks(&self) -> usize {
        self.base_rows * self.lift
    }

    /// Boundary condition of this coupled code.
    #[inline]
    #[must_use]
    pub const fn boundary(&self) -> CouplingBoundary {
        self.boundary
    }

    /// Contiguous variable coordinate range owned by variable section `section`,
    /// or `None` if `section >= coupling_length()`.
    #[inline]
    #[must_use]
    pub fn section_variable_range(&self, section: usize) -> Option<Range<usize>> {
        if section >= self.length {
            return None;
        }
        let width = self.section_variables();
        let start = section * width;
        Some(start..start + width)
    }

    /// Contiguous logical check range owned by check section `section`,
    /// or `None` if `section` exceeds the check-section count
    /// (`coupling_length() + memory()` for terminated, `coupling_length()` for
    /// tail-biting).
    #[inline]
    #[must_use]
    pub fn section_logical_check_range(&self, section: usize) -> Option<Range<usize>> {
        if section >= self.check_section_count() {
            return None;
        }
        let height = self.section_checks();
        let start = section * height;
        Some(start..start + height)
    }

    /// Contiguous active check range owned by check section `section` inside
    /// `inner`'s compressed active graph, or `None` if `section` is out of range.
    #[inline]
    #[must_use]
    pub fn section_active_check_range(&self, section: usize) -> Option<Range<usize>> {
        if section >= self.check_section_count() {
            return None;
        }
        let start = self.section_active_offsets[section] as usize;
        let end = self.section_active_offsets[section + 1] as usize;
        Some(start..end)
    }

    #[inline]
    fn check_section_count(&self) -> usize {
        self.section_active_offsets.len() - 1
    }
}

impl<C: Code> Code for SpatialCode<C> {
    type Field = C::Field;

    #[inline]
    fn length(&self) -> usize {
        self.inner.length()
    }
}

impl<C: Membership> Membership for SpatialCode<C> {
    type Workspace = C::Workspace;
    type Error = C::Error;

    #[inline]
    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.inner.membership_workspace()
    }

    #[inline]
    #[track_caller]
    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error> {
        self.inner.contains(word, workspace)
    }
}

impl<C: Syndrome> Syndrome for SpatialCode<C> {
    type Workspace = C::Workspace;
    type Error = C::Error;

    #[inline]
    fn check_count(&self) -> usize {
        self.inner.check_count()
    }

    #[inline]
    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.inner.syndrome_workspace()
    }

    #[inline]
    #[track_caller]
    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        self.inner.syndrome_into(word, out, workspace)
    }
}

impl private::Sealed for SpatialCode<BinaryCode> {}

impl BinaryPresentation for SpatialCode<BinaryCode> {
    #[inline]
    fn binary_code(&self) -> &BinaryCode {
        &self.inner
    }
}

impl<F: Field> private::Sealed for SpatialCode<WeightedCode<F>> {}

impl<F: Field> WeightedPresentation<F> for SpatialCode<WeightedCode<F>> {
    #[inline]
    fn weighted_code(&self) -> &WeightedCode<F> {
        &self.inner
    }
}

fn validate_spatial_plan<W>(
    components: &[Protograph<W>],
    length: usize,
    lift: usize,
    boundary: CouplingBoundary,
) -> Result<SpatialPlan, Error> {
    let memory = components.len().saturating_sub(1);
    if components.is_empty() || length == 0 {
        return Err(Error::InvalidCoupling { length, memory });
    }
    let base_rows = components[0].base_rows();
    let base_cols = components[0].base_cols();
    for comp in &components[1..] {
        if comp.base_rows() != base_rows || comp.base_cols() != base_cols {
            return Err(Error::InvalidCoupling { length, memory });
        }
    }
    if lift == 0 {
        return Err(Error::InvalidLift { lift });
    }

    let check_sections = match boundary {
        CouplingBoundary::Terminated => length.checked_add(memory).ok_or(Error::Capacity {
            rows: length,
            cols: memory,
        })?,
        CouplingBoundary::TailBiting => length,
    };
    let section_checks = base_rows.checked_mul(lift).ok_or(Error::Capacity {
        rows: base_rows,
        cols: base_cols,
    })?;
    let section_vars = base_cols.checked_mul(lift).ok_or(Error::Capacity {
        rows: base_rows,
        cols: base_cols,
    })?;
    let total_logical_checks =
        check_sections
            .checked_mul(section_checks)
            .ok_or(Error::Capacity {
                rows: check_sections,
                cols: length,
            })?;
    let total_vars = length.checked_mul(section_vars).ok_or(Error::Capacity {
        rows: check_sections,
        cols: length,
    })?;
    let _ = check_sections.checked_add(1).ok_or(Error::Capacity {
        rows: check_sections,
        cols: length,
    })?;
    let total_vars_u32 = u32::try_from(total_vars).map_err(|_| Error::Capacity {
        rows: total_logical_checks,
        cols: total_vars,
    })?;
    if u32::try_from(total_logical_checks).is_err() || u32::try_from(check_sections).is_err() {
        return Err(Error::Capacity {
            rows: total_logical_checks,
            cols: total_vars,
        });
    }

    let mut max_section_edges = 0usize;
    for comp in components {
        validate_edge_shifts(comp.edges(), lift)?;
        max_section_edges =
            max_section_edges
                .checked_add(comp.edge_count())
                .ok_or(Error::Capacity {
                    rows: total_logical_checks,
                    cols: total_vars,
                })?;
    }

    Ok(SpatialPlan {
        length,
        memory,
        base_rows,
        base_cols,
        check_sections,
        total_logical_checks,
        total_vars_u32,
        max_section_edges,
    })
}

fn couple_builder<W: LiftWeight>(
    components: &[Protograph<W>],
    length: usize,
    lift: usize,
    boundary: CouplingBoundary,
) -> Result<CoupledSetup<W>, Error> {
    let plan = validate_spatial_plan(components, length, lift, boundary)?;
    let mut section_active_offsets = try_reserve_vec::<u32>(plan.check_sections + 1)?;
    let mut builder = LiftedCsrBuilder::new();
    let mut section_edges = try_reserve_vec::<SectionBaseEdge<W>>(plan.max_section_edges)?;

    for s in 0..plan.check_sections {
        section_active_offsets.push(builder.active_check_count_u32());
        section_edges.clear();
        match boundary {
            CouplingBoundary::Terminated => {
                let j_min = s.saturating_sub(plan.length - 1);
                let j_max = s.min(plan.memory);
                for (j, comp) in components.iter().enumerate().take(j_max + 1).skip(j_min) {
                    push_component_edges(&mut section_edges, comp, s - j, plan.base_cols);
                }
            }
            CouplingBoundary::TailBiting => {
                for (j, comp) in components.iter().enumerate() {
                    let j_mod = j % plan.length;
                    let t = if s >= j_mod {
                        s - j_mod
                    } else {
                        plan.length - (j_mod - s)
                    };
                    push_component_edges(&mut section_edges, comp, t, plan.base_cols);
                }
            }
        }
        builder.emit_section(s, plan.base_rows, lift, &mut section_edges)?;
    }
    section_active_offsets.push(builder.active_check_count_u32());

    Ok(CoupledSetup {
        plan,
        builder,
        section_active_offsets: section_active_offsets.into_boxed_slice(),
    })
}

#[inline]
fn push_component_edges<W: Copy>(
    out: &mut alloc::vec::Vec<SectionBaseEdge<W>>,
    comp: &Protograph<W>,
    var_section: usize,
    base_cols: usize,
) {
    let var_block_base = var_section * base_cols;
    for &edge in comp.edges() {
        out.push(SectionBaseEdge {
            base_row: edge.row,
            var_block: var_block_base + edge.col,
            shift: edge.shift,
            weight: edge.weight,
        });
    }
}

fn certify_spatial_from_inner<C, I>(
    spatial: &SpatialCode<C>,
    inner_cert: &Certified<I>,
) -> Result<Certified<SpatialCode<C>>, Error>
where
    C: Code + Clone,
    I: Code,
{
    let mut indep = try_reserve_vec::<u32>(inner_cert.independent_active_rows().len())?;
    indep.extend_from_slice(inner_cert.independent_active_rows());
    let mut info = try_reserve_vec::<usize>(inner_cert.default_information_set().len())?;
    info.extend_from_slice(inner_cert.default_information_set());
    Ok(Certified::from_parts(
        spatial.clone(),
        inner_cert.rank(),
        indep.into_boxed_slice(),
        info.into_boxed_slice(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldElem, FiniteField};
    use fgraph::weight::Weighted;
    use gfm::bits::BitMatrix;
    use gfm::dense::Matrix;
    use linear_code::code::{Dimension, Gf1};

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn memory_zero_and_length_one_match_single_protograph() {
        let b0 = Protograph::<()>::from_entries(2, 3, &[(0, 0, 1), (1, 2, 2)]).unwrap();
        let lifted = b0.lift_binary(3).unwrap();

        let term = SpatialCode::<BinaryCode>::couple_binary(
            core::slice::from_ref(&b0),
            1,
            3,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        let tb = SpatialCode::<BinaryCode>::couple_binary(
            core::slice::from_ref(&b0),
            1,
            3,
            CouplingBoundary::TailBiting,
        )
        .unwrap();

        assert_eq!(term.inner(), &lifted);
        assert_eq!(tb.inner(), &lifted);
        assert_eq!(term.coupling_length(), 1);
        assert_eq!(term.memory(), 0);
        assert_eq!(term.lift(), 3);
        assert_eq!(term.base_rows(), 2);
        assert_eq!(term.base_cols(), 3);
        assert_eq!(term.section_variables(), 9);
        assert_eq!(term.section_checks(), 6);
        assert_eq!(term.boundary(), CouplingBoundary::Terminated);
        assert_eq!(tb.boundary(), CouplingBoundary::TailBiting);
        assert_eq!(term.section_variable_range(0), Some(0..9));
        assert_eq!(term.section_variable_range(1), None);
        assert_eq!(term.section_logical_check_range(0), Some(0..6));
        assert_eq!(term.section_logical_check_range(1), None);
        assert_eq!(term.section_active_check_range(0), Some(0..6));
        assert_eq!(term.section_active_check_range(1), None);
        assert_eq!(term.binary_code(), &lifted);
        assert_eq!(term.into_inner(), lifted);
    }

    #[test]
    fn terminated_coupling_geometry_and_empty_section_offsets() {
        // B_0 has row 0; B_1 is empty (causes check section 1 at L=1, mu=2 to be empty);
        // B_2 has row 1.
        let b0 = Protograph::<()>::from_entries(2, 2, &[(0, 0, 0)]).unwrap();
        let b1 = Protograph::<()>::from_entries(2, 2, &[]).unwrap();
        let b2 = Protograph::<()>::from_entries(2, 2, &[(1, 1, 1)]).unwrap();

        let sc = SpatialCode::<BinaryCode>::couple_binary(
            &[b0.clone(), b1.clone(), b2.clone()],
            1,
            2,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        // Check sections: L + mu = 3 (6 logical checks total, 4 variables).
        assert_eq!(sc.length(), 4);
        assert_eq!(sc.check_count(), 12);
        assert_eq!(sc.inner().active_check_count(), 4);
        assert_eq!(sc.section_logical_check_range(0), Some(0..4));
        assert_eq!(sc.section_logical_check_range(1), Some(4..8));
        assert_eq!(sc.section_logical_check_range(2), Some(8..12));
        assert_eq!(sc.section_logical_check_range(3), None);
        assert_eq!(sc.section_active_check_range(0), Some(0..2));
        assert_eq!(sc.section_active_check_range(1), Some(2..2));
        assert_eq!(sc.section_active_check_range(2), Some(2..4));
        assert_eq!(sc.section_active_check_range(3), None);

        // L = 3, mu = 2: check sections = 5.
        let sc3 = SpatialCode::<BinaryCode>::couple_binary(
            &[b0, b1, b2],
            3,
            2,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        assert_eq!(sc3.length(), 12);
        assert_eq!(sc3.check_count(), 20);
        // Check section 0: B_0(t=0) -> 2 active
        // Check section 1: B_0(t=1) + B_1(t=0) -> 2 active
        // Check section 2: B_0(t=2) + B_1(t=1) + B_2(t=0) -> 4 active
        // Check section 3: B_1(t=2) + B_2(t=1) -> 2 active
        // Check section 4: B_2(t=2) -> 2 active
        assert_eq!(sc3.section_active_check_range(0), Some(0..2));
        assert_eq!(sc3.section_active_check_range(1), Some(2..4));
        assert_eq!(sc3.section_active_check_range(2), Some(4..8));
        assert_eq!(sc3.section_active_check_range(3), Some(8..10));
        assert_eq!(sc3.section_active_check_range(4), Some(10..12));

        let cert = sc3.certify().unwrap();
        assert_eq!(cert.dimension(), 12 - cert.rank());
        assert_eq!(cert.inner().coupling_length(), 3);
        let zero = [Elem::<Gf1>::ZERO; 12];
        cert.membership_workspace().unwrap();
        assert!(cert.contains(&zero, &mut ()).unwrap());
        let mut syn = [Elem::<Gf1>::ONE; 20];
        cert.syndrome_workspace().unwrap();
        cert.syndrome_into(&zero, &mut syn, &mut ()).unwrap();
        assert_eq!(syn, [Elem::<Gf1>::ZERO; 20]);
    }

    #[test]
    fn tail_biting_wraparound_collisions_cancel_and_sum_when_length_le_memory() {
        // L = 2, mu = 2 (L <= memory):
        // s = 0 receives B_0(t=0), B_1(t=1), B_2(t=0) -> B_0 and B_2 collide on t = 0!
        // s = 1 receives B_0(t=1), B_1(t=0), B_2(t=1) -> B_0 and B_2 collide on t = 1!
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 1, 2)]).unwrap();
        let b2 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
        // B_0 and B_2 cancel completely on both sections, leaving only B_1!
        let tb = SpatialCode::<BinaryCode>::couple_binary(
            &[b0, b1, b2],
            2,
            3,
            CouplingBoundary::TailBiting,
        )
        .unwrap();
        assert_eq!(tb.length(), 12);
        assert_eq!(tb.check_count(), 6);
        assert_eq!(tb.inner().active_check_count(), 6);

        let mut expected = BitMatrix::zeros(6, 12).unwrap();
        for i in 0..3 {
            // s = 0, t = 1: var col = 6 + 3 + (i + 2) % 3
            expected.set(i, 9 + ((i + 2) % 3), true);
            // s = 1, t = 0: var col = 0 + 3 + (i + 2) % 3
            expected.set(3 + i, 3 + ((i + 2) % 3), true);
        }
        assert_eq!(tb.inner().to_bit_matrix().unwrap(), expected);

        // Weighted tail-biting L = 1, mu = 2 over GF(256) and Mersenne31:
        // All 3 components map t = 0 into s = 0.
        let g = Elem::<Gf256>::from_index(5).unwrap();
        let wb0 = Protograph::<Weighted<Gf256>>::from_weighted_entries(
            1,
            1,
            &[(0, 0, 0, Weighted::new(g).unwrap())],
        )
        .unwrap();
        let wb1 = Protograph::<Weighted<Gf256>>::from_weighted_entries(
            1,
            1,
            &[(0, 0, 0, Weighted::new(g).unwrap())],
        )
        .unwrap();
        let wb2 = Protograph::<Weighted<Gf256>>::from_weighted_entries(
            1,
            1,
            &[(0, 0, 0, Weighted::new(Elem::<Gf256>::ONE).unwrap())],
        )
        .unwrap();
        // g + g + 1 = 1 in GF(256).
        let wtb = SpatialCode::<WeightedCode<Gf256>>::couple_weighted(
            &[wb0, wb1, wb2],
            1,
            2,
            CouplingBoundary::TailBiting,
        )
        .unwrap();
        let expected_dense = Matrix::<Gf256>::identity(2).unwrap();
        assert_eq!(wtb.inner().to_dense().unwrap(), expected_dense);
        assert_eq!(wtb.weighted_code(), wtb.inner());
        let wcert = wtb.certify().unwrap();
        assert_eq!(wcert.rank(), 2);
        assert_eq!(wcert.dimension(), 0);

        // Odd characteristic Mersenne31: a + (-a) = 0 cancels completely!
        let a = Elem::<Mersenne31>::from_raw(11);
        let mb0 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
            1,
            1,
            &[(0, 0, 1, Weighted::new(a).unwrap())],
        )
        .unwrap();
        let mb1 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
            1,
            1,
            &[(0, 0, 1, Weighted::new(a.neg()).unwrap())],
        )
        .unwrap();
        let mtb = SpatialCode::<WeightedCode<Mersenne31>>::couple_weighted(
            &[mb0, mb1],
            1,
            2,
            CouplingBoundary::TailBiting,
        )
        .unwrap();
        assert_eq!(mtb.inner().active_check_count(), 0);
        assert_eq!(mtb.inner().logical_check_count(), 2);
        assert_eq!(mtb.section_active_check_range(0), Some(0..0));
        let mcert = mtb.certify().unwrap();
        assert_eq!(mcert.rank(), 0);
        assert_eq!(mcert.dimension(), 2);
    }

    #[test]
    fn coupling_validation_errors() {
        let b_ok = Protograph::<()>::from_entries(1, 2, &[(0, 0, 2)]).unwrap();
        let b_bad_dims = Protograph::<()>::from_entries(2, 2, &[]).unwrap();

        assert_eq!(
            SpatialCode::<BinaryCode>::couple_binary(&[], 4, 2, CouplingBoundary::Terminated),
            Err(Error::InvalidCoupling {
                length: 4,
                memory: 0
            })
        );
        assert_eq!(
            SpatialCode::<BinaryCode>::couple_binary(
                core::slice::from_ref(&b_ok),
                0,
                2,
                CouplingBoundary::TailBiting
            ),
            Err(Error::InvalidCoupling {
                length: 0,
                memory: 0
            })
        );
        assert_eq!(
            SpatialCode::<BinaryCode>::couple_binary(
                &[b_ok.clone(), b_bad_dims],
                3,
                2,
                CouplingBoundary::Terminated
            ),
            Err(Error::InvalidCoupling {
                length: 3,
                memory: 1
            })
        );
        assert_eq!(
            SpatialCode::<BinaryCode>::couple_binary(
                core::slice::from_ref(&b_ok),
                2,
                0,
                CouplingBoundary::Terminated
            ),
            Err(Error::InvalidLift { lift: 0 })
        );
        assert_eq!(
            SpatialCode::<BinaryCode>::couple_binary(
                core::slice::from_ref(&b_ok),
                2,
                2,
                CouplingBoundary::Terminated
            ),
            Err(Error::InvalidShift { shift: 2, lift: 2 })
        );
        let res_term = SpatialCode::<BinaryCode>::couple_binary(
            core::slice::from_ref(&b_ok),
            usize::MAX,
            2,
            CouplingBoundary::Terminated,
        );
        assert!(matches!(res_term, Err(Error::Capacity { .. })));
        let res_tb = SpatialCode::<BinaryCode>::couple_binary(
            core::slice::from_ref(&b_ok),
            u32::MAX as usize,
            2,
            CouplingBoundary::TailBiting,
        );
        assert!(matches!(res_tb, Err(Error::Capacity { .. })));
        let b_empty_rows = Protograph::<()>::from_entries(0, 1, &[]).unwrap();
        let res_empty = SpatialCode::<BinaryCode>::couple_binary(
            &[b_empty_rows],
            usize::MAX,
            1,
            CouplingBoundary::TailBiting,
        );
        assert!(matches!(res_empty, Err(Error::Capacity { .. })));
    }
}
