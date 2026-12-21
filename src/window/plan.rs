use crate::alloc_util::try_reserve_vec;
use crate::code::{BinaryCode, WeightedCode};
use crate::construction::{CouplingBoundary, SpatialCode};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::hash::{Hash, Hasher};
use core::mem::size_of;
use core::ops::Range;
use fgf::Field;
use fgf::binary::BinaryField;
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;
use linear_code::code::Code;

/// Summary report produced by sliding-window spatially-coupled decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowReport {
    /// Number of variable sections committed across the coupled chain.
    pub sections_committed: usize,
    /// Total belief-propagation iterations executed across active window steps.
    pub total_iterations: u64,
    /// Number of active window steps whose local decoder did not converge.
    pub unconverged_windows: usize,
    /// Number of active mother-code parity checks satisfied by the final word.
    pub satisfied_checks: u32,
    /// Total number of active mother-code parity checks evaluated.
    pub active_checks: u32,
    /// Whether every active mother-code parity check was satisfied.
    pub converged: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowStep {
    pub(crate) a_section: usize,
    pub(crate) b_section: usize,
    pub(crate) local_vars: usize,
    pub(crate) target_local_start: usize,
    pub(crate) target_local_end: usize,
    pub(crate) template_idx: usize,
    pub(crate) first_global_check: u32,
    pub(crate) global_check_count: u32,
    pub(crate) has_active_checks: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PlanMeta {
    width: usize,
    coupling_length: usize,
    memory: usize,
    section_variables: usize,
    mother_vars: usize,
    mother_active_checks: u32,
    mother_edges: usize,
    max_window_vars: usize,
    max_window_edges: usize,
    max_window_check_degree: usize,
    code_hash: u64,
    plan_id: Arc<()>,
    steps: Box<[WindowStep]>,
}

impl PlanMeta {
    #[inline]
    pub(crate) const fn mother_vars(&self) -> usize {
        self.mother_vars
    }

    #[inline]
    pub(crate) const fn mother_active_checks(&self) -> u32 {
        self.mother_active_checks
    }

    #[inline]
    pub(crate) const fn mother_edges(&self) -> usize {
        self.mother_edges
    }

    #[inline]
    pub(crate) const fn plan_id(&self) -> &Arc<()> {
        &self.plan_id
    }

    #[inline]
    pub(crate) fn steps(&self) -> &[WindowStep] {
        &self.steps
    }

    #[track_caller]
    pub(crate) fn assert_matches_code<C: Code>(
        &self,
        code: &SpatialCode<C>,
        active_checks: usize,
        op: &str,
    ) {
        assert_eq!(
            code.boundary(),
            CouplingBoundary::Terminated,
            "{op}: sliding-window decoding requires CouplingBoundary::Terminated"
        );
        assert_eq!(
            code.coupling_length(),
            self.coupling_length,
            "{op}: code coupling_length {} does not match plan coupling_length {}",
            code.coupling_length(),
            self.coupling_length
        );
        assert_eq!(
            code.memory(),
            self.memory,
            "{op}: code memory {} does not match plan memory {}",
            code.memory(),
            self.memory
        );
        assert_eq!(
            code.section_variables(),
            self.section_variables,
            "{op}: code section_variables {} does not match plan section_variables {}",
            code.section_variables(),
            self.section_variables
        );
        assert_eq!(
            code.length(),
            self.mother_vars,
            "{op}: code length {} does not match plan mother length {}",
            code.length(),
            self.mother_vars
        );
        assert_eq!(
            active_checks, self.mother_active_checks as usize,
            "{op}: code active_check_count {active_checks} does not match plan active_check_count {}",
            self.mother_active_checks
        );
    }

    #[track_caller]
    pub(crate) fn assert_code_hash(&self, code_hash: u64, op: &str) {
        assert_eq!(
            code_hash, self.code_hash,
            "{op}: spatial code graph does not match the code used to build this window plan"
        );
    }
}

struct StructuralHasher(u64);

impl StructuralHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }
}

impl Hasher for StructuralHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

fn hash_spatial_header<C: Code>(code: &SpatialCode<C>, hasher: &mut StructuralHasher) {
    code.coupling_length().hash(hasher);
    code.memory().hash(hasher);
    code.lift().hash(hasher);
    code.base_rows().hash(hasher);
    code.base_cols().hash(hasher);
    code.length().hash(hasher);
    let check_sections = code.coupling_length() + code.memory();
    for section in 0..check_sections {
        let range = code
            .section_active_check_range(section)
            .expect("terminated check section in bounds");
        range.start.hash(hasher);
        range.end.hash(hasher);
    }
}

fn hash_tanner_graph(graph: &TannerGraph, hasher: &mut StructuralHasher) {
    graph.variable_count().hash(hasher);
    graph.check_count().hash(hasher);
    graph.edge_count().hash(hasher);
    for check in 0..graph.check_count() {
        if let Some(neighbors) = graph.check_neighbors(check) {
            neighbors.len().hash(hasher);
            neighbors.hash(hasher);
        }
    }
}

pub(crate) fn hash_binary_spatial(code: &SpatialCode<BinaryCode>) -> u64 {
    let mut hasher = StructuralHasher::new();
    hash_spatial_header(code, &mut hasher);
    hash_tanner_graph(code.inner().graph(), &mut hasher);
    hasher.finish()
}

pub(crate) fn hash_weighted_spatial<F: Field>(code: &SpatialCode<WeightedCode<F>>) -> u64 {
    let mut hasher = StructuralHasher::new();
    hash_spatial_header(code, &mut hasher);
    let graph = code.inner().graph();
    hash_tanner_graph(graph.topology(), &mut hasher);
    for check in 0..graph.check_count() {
        if let Some(weights) = graph.check_weights(check) {
            for weight in weights {
                weight.get().hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

struct WindowGeometry {
    width: usize,
    coupling_length: usize,
    memory: usize,
    section_variables: usize,
    mother_vars: usize,
    mother_active_checks: u32,
    flush_check_sections: usize,
}

struct TemplateMetrics {
    vars: usize,
    checks: u32,
    edges: usize,
    max_check_degree: usize,
}

#[inline]
fn cap_err(rows: usize, cols: usize) -> Error {
    Error::Capacity { rows, cols }
}

fn validate_window_geometry<C: Code>(
    code: &SpatialCode<C>,
    width: usize,
    active_checks: usize,
) -> Result<WindowGeometry, Error> {
    if code.boundary() != CouplingBoundary::Terminated {
        return Err(Error::UnsupportedWindowBoundary);
    }
    let coupling_length = code.coupling_length();
    let memory = code.memory();
    if width == 0 || (width < coupling_length && width <= memory) {
        return Err(Error::InvalidWindow { width, memory });
    }
    let section_variables = code.section_variables();
    let mother_vars = code.length();
    if coupling_length.checked_mul(section_variables) != Some(mother_vars)
        || u32::try_from(mother_vars).is_err()
    {
        return Err(cap_err(active_checks, mother_vars));
    }
    let mother_active_checks =
        u32::try_from(active_checks).map_err(|_| cap_err(active_checks, mother_vars))?;
    let flush_check_sections = coupling_length
        .checked_add(memory)
        .ok_or_else(|| cap_err(coupling_length, memory))?;
    Ok(WindowGeometry {
        width,
        coupling_length,
        memory,
        section_variables,
        mother_vars,
        mother_active_checks,
        flush_check_sections,
    })
}

fn build_plan_core<C, G, H, B, E>(
    code: &SpatialCode<C>,
    width: usize,
    active_checks: usize,
    mother_edges: usize,
    compute_hash: H,
    mut build_template: B,
    mut graph_eq: E,
) -> Result<(PlanMeta, Box<[G]>), Error>
where
    C: Code,
    H: FnOnce(&SpatialCode<C>) -> u64,
    B: FnMut(u32, usize, Range<usize>, usize) -> Result<(G, TemplateMetrics), Error>,
    E: FnMut(&G, &G) -> bool,
{
    let geom = validate_window_geometry(code, width, active_checks)?;
    let code_hash = compute_hash(code);
    let mut steps = try_reserve_vec::<WindowStep>(geom.coupling_length)?;
    let mut templates = Vec::<G>::new();
    let mut max_window_vars = 0usize;
    let mut max_window_edges = 0usize;
    let mut max_window_check_degree = 0usize;

    for t in 0..geom.coupling_length {
        let a_section = t.saturating_sub(geom.memory);
        let b_section = t + geom.width.min(geom.coupling_length - t);
        let window_sections = b_section - a_section;
        let local_vars = window_sections
            .checked_mul(geom.section_variables)
            .ok_or_else(|| cap_err(window_sections, geom.section_variables))?;
        let local_vars_u32 = u32::try_from(local_vars)
            .map_err(|_| cap_err(geom.flush_check_sections, local_vars))?;
        let global_var_start = a_section * geom.section_variables;
        let target_local_start = (t - a_section) * geom.section_variables;
        let target_local_end = target_local_start + geom.section_variables;
        let check_sections = if b_section < geom.coupling_length {
            t..b_section
        } else {
            t..geom.flush_check_sections
        };
        let (first_global_check, global_check_count) = if check_sections.is_empty() {
            (0u32, 0u32)
        } else {
            let start = code
                .section_active_check_range(check_sections.start)
                .expect("section in bounds")
                .start;
            let end = code
                .section_active_check_range(check_sections.end - 1)
                .expect("section in bounds")
                .end;
            (
                u32::try_from(start).expect("active check fits u32"),
                u32::try_from(end - start).expect("active check count fits u32"),
            )
        };

        let (template, metrics) =
            build_template(local_vars_u32, global_var_start, check_sections, local_vars)?;
        let has_active_checks = metrics.checks > 0;
        debug_assert_eq!(global_check_count, metrics.checks);
        let template_idx = if let Some(idx) = templates
            .iter()
            .position(|existing| graph_eq(existing, &template))
        {
            idx
        } else {
            let idx = templates.len();
            templates.try_reserve(1).map_err(|_| Error::Allocation {
                bytes: size_of::<G>(),
            })?;
            templates.push(template);
            max_window_vars = max_window_vars.max(metrics.vars);
            max_window_edges = max_window_edges.max(metrics.edges);
            max_window_check_degree = max_window_check_degree.max(metrics.max_check_degree);
            idx
        };

        steps.push(WindowStep {
            a_section,
            b_section,
            local_vars,
            target_local_start,
            target_local_end,
            template_idx,
            first_global_check,
            global_check_count,
            has_active_checks,
        });
    }

    let meta = PlanMeta {
        width: geom.width,
        coupling_length: geom.coupling_length,
        memory: geom.memory,
        section_variables: geom.section_variables,
        mother_vars: geom.mother_vars,
        mother_active_checks: geom.mother_active_checks,
        mother_edges,
        max_window_vars,
        max_window_edges,
        max_window_check_degree,
        code_hash,
        plan_id: Arc::new(()),
        steps: steps.into_boxed_slice(),
    };
    Ok((meta, templates.into_boxed_slice()))
}

/// Precomputed terminated sliding-window geometry and deduplicated local
/// factor-graph templates for a binary [`SpatialCode<BinaryCode>`].
#[derive(Debug, Clone)]
pub struct BinaryWindowPlan {
    meta: PlanMeta,
    templates: Box<[TannerGraph]>,
}

impl BinaryWindowPlan {
    /// Builds a causal terminated sliding-window plan of `width` variable
    /// sections over `code`.
    ///
    /// Deduplicates identical local window [`TannerGraph`] templates using full
    /// structural equality.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::UnsupportedWindowBoundary`] if `code.boundary()` is
    ///   not [`CouplingBoundary::Terminated`].
    /// - Returns [`Error::InvalidWindow`] unless
    ///   `width >= 1 && (width >= code.coupling_length() || width > code.memory())`.
    /// - Returns [`Error::Capacity`], [`Error::Allocation`], or [`Error::Graph`]
    ///   if template construction overflows or allocation fails.
    pub fn new(code: &SpatialCode<BinaryCode>, width: usize) -> Result<Self, Error> {
        let graph = code.inner().graph();
        let mut offsets = Vec::<usize>::new();
        let mut vars = Vec::<u32>::new();
        let (meta, templates) = build_plan_core(
            code,
            width,
            code.inner().active_check_count(),
            code.inner().edge_count(),
            hash_binary_spatial,
            |local_vars_u32, global_var_start, check_sections, local_vars| {
                let global_var_end = global_var_start + local_vars;
                offsets.clear();
                offsets.try_reserve(1).map_err(|_| Error::Allocation {
                    bytes: size_of::<usize>(),
                })?;
                offsets.push(0);
                vars.clear();

                for section in check_sections {
                    let check_range = code
                        .section_active_check_range(section)
                        .expect("section in bounds");
                    offsets
                        .try_reserve(check_range.len())
                        .map_err(|_| Error::Allocation {
                            bytes: check_range.len().saturating_mul(size_of::<usize>()),
                        })?;
                    for check in check_range {
                        let check_u32 = u32::try_from(check).expect("active check fits u32");
                        let neighbors = graph
                            .check_neighbors(check_u32)
                            .expect("active check in bounds");
                        vars.try_reserve(neighbors.len())
                            .map_err(|_| Error::Allocation {
                                bytes: neighbors.len().saturating_mul(size_of::<u32>()),
                            })?;
                        for &var in neighbors {
                            let var_usize = var as usize;
                            assert!(
                                var_usize >= global_var_start && var_usize < global_var_end,
                                "BinaryWindowPlan::new: check {check} variable {var_usize} falls outside window [{global_var_start}, {global_var_end})"
                            );
                            let local_var = u32::try_from(var_usize - global_var_start)
                                .expect("local variable fits u32");
                            vars.push(local_var);
                        }
                        offsets.push(vars.len());
                    }
                }

                let template = TannerGraph::from_csr(local_vars_u32, &offsets, &vars)?;
                let metrics = TemplateMetrics {
                    vars: template.variable_count() as usize,
                    checks: template.check_count(),
                    edges: template.edge_count() as usize,
                    max_check_degree: template.max_check_degree() as usize,
                };
                Ok((template, metrics))
            },
            PartialEq::eq,
        )?;
        Ok(Self { meta, templates })
    }

    #[inline]
    pub(crate) const fn meta(&self) -> &PlanMeta {
        &self.meta
    }

    #[inline]
    pub(crate) fn templates(&self) -> &[TannerGraph] {
        &self.templates
    }

    /// Configured sliding-window width in variable sections.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.meta.width
    }

    /// Coupling chain length `L` (number of variable sections).
    #[inline]
    #[must_use]
    pub const fn coupling_length(&self) -> usize {
        self.meta.coupling_length
    }

    /// Coupling memory `mu`.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> usize {
        self.meta.memory
    }

    /// Number of variable coordinates in each variable section.
    #[inline]
    #[must_use]
    pub const fn section_variables(&self) -> usize {
        self.meta.section_variables
    }

    /// Number of distinct local [`TannerGraph`] templates retained after deduplication.
    #[inline]
    #[must_use]
    pub const fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Maximum variable count across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_variables(&self) -> usize {
        self.meta.max_window_vars
    }

    /// Maximum edge count across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_edges(&self) -> usize {
        self.meta.max_window_edges
    }

    /// Maximum check-node degree across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_check_degree(&self) -> usize {
        self.meta.max_window_check_degree
    }
}

/// Precomputed terminated sliding-window geometry and deduplicated weighted
/// local factor-graph templates for a non-binary [`SpatialCode<WeightedCode<F>>`].
#[derive(Debug, Clone)]
pub struct QaryWindowPlan<F: BinaryField> {
    meta: PlanMeta,
    templates: Box<[WeightedTannerGraph<F>]>,
}

fn weighted_graph_eq<F: BinaryField>(
    a: &WeightedTannerGraph<F>,
    b: &WeightedTannerGraph<F>,
) -> bool {
    if a.topology() != b.topology() {
        return false;
    }
    for check in 0..a.check_count() {
        match (a.check_weights(check), b.check_weights(check)) {
            (Some(xs), Some(ys)) => {
                if xs.len() != ys.len() || xs.iter().zip(ys.iter()).any(|(x, y)| x.get() != y.get())
                {
                    return false;
                }
            }
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

impl<F: BinaryField> QaryWindowPlan<F> {
    /// Builds a causal terminated sliding-window plan of `width` variable
    /// sections over weighted `code`.
    ///
    /// Deduplicates identical local window [`WeightedTannerGraph<F>`] templates
    /// using full structural and weight equality.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::UnsupportedWindowBoundary`] if `code.boundary()` is
    ///   not [`CouplingBoundary::Terminated`].
    /// - Returns [`Error::InvalidWindow`] unless
    ///   `width >= 1 && (width >= code.coupling_length() || width > code.memory())`.
    /// - Returns [`Error::Capacity`], [`Error::Allocation`], or [`Error::Graph`]
    ///   if template construction overflows or allocation fails.
    pub fn new(code: &SpatialCode<WeightedCode<F>>, width: usize) -> Result<Self, Error> {
        let graph = code.inner().graph();
        let topo = graph.topology();
        let mut offsets = Vec::<usize>::new();
        let mut vars = Vec::<u32>::new();
        let mut weights = Vec::<Weighted<F>>::new();
        let (meta, templates) = build_plan_core(
            code,
            width,
            code.inner().active_check_count(),
            code.inner().edge_count(),
            hash_weighted_spatial,
            |local_vars_u32, global_var_start, check_sections, local_vars| {
                let global_var_end = global_var_start + local_vars;
                offsets.clear();
                offsets.try_reserve(1).map_err(|_| Error::Allocation {
                    bytes: size_of::<usize>(),
                })?;
                offsets.push(0);
                vars.clear();
                weights.clear();

                for section in check_sections {
                    let check_range = code
                        .section_active_check_range(section)
                        .expect("section in bounds");
                    offsets
                        .try_reserve(check_range.len())
                        .map_err(|_| Error::Allocation {
                            bytes: check_range.len().saturating_mul(size_of::<usize>()),
                        })?;
                    for check in check_range {
                        let check_u32 = u32::try_from(check).expect("active check fits u32");
                        let neighbors = topo
                            .check_neighbors(check_u32)
                            .expect("active check in bounds");
                        let check_weights = graph
                            .check_weights(check_u32)
                            .expect("active check weights in bounds");
                        vars.try_reserve(neighbors.len())
                            .map_err(|_| Error::Allocation {
                                bytes: neighbors.len().saturating_mul(size_of::<u32>()),
                            })?;
                        weights.try_reserve(check_weights.len()).map_err(|_| {
                            Error::Allocation {
                                bytes: check_weights.len().saturating_mul(size_of::<Weighted<F>>()),
                            }
                        })?;
                        for (&var, &weight) in neighbors.iter().zip(check_weights) {
                            let var_usize = var as usize;
                            assert!(
                                var_usize >= global_var_start && var_usize < global_var_end,
                                "QaryWindowPlan::new: check {check} variable {var_usize} falls outside window [{global_var_start}, {global_var_end})"
                            );
                            let local_var = u32::try_from(var_usize - global_var_start)
                                .expect("local variable fits u32");
                            vars.push(local_var);
                            weights.push(weight);
                        }
                        offsets.push(vars.len());
                    }
                }

                let template =
                    WeightedTannerGraph::from_csr(local_vars_u32, &offsets, &vars, &weights)?;
                let metrics = TemplateMetrics {
                    vars: template.variable_count() as usize,
                    checks: template.check_count(),
                    edges: template.edge_count() as usize,
                    max_check_degree: template.max_check_degree() as usize,
                };
                Ok((template, metrics))
            },
            weighted_graph_eq,
        )?;
        Ok(Self { meta, templates })
    }

    #[inline]
    pub(crate) const fn meta(&self) -> &PlanMeta {
        &self.meta
    }

    #[inline]
    pub(crate) fn templates(&self) -> &[WeightedTannerGraph<F>] {
        &self.templates
    }

    /// Configured sliding-window width in variable sections.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.meta.width
    }

    /// Coupling chain length `L` (number of variable sections).
    #[inline]
    #[must_use]
    pub const fn coupling_length(&self) -> usize {
        self.meta.coupling_length
    }

    /// Coupling memory `mu`.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> usize {
        self.meta.memory
    }

    /// Number of variable coordinates in each variable section.
    #[inline]
    #[must_use]
    pub const fn section_variables(&self) -> usize {
        self.meta.section_variables
    }

    /// Number of distinct local [`WeightedTannerGraph<F>`] templates retained after deduplication.
    #[inline]
    #[must_use]
    pub const fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Maximum variable count across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_variables(&self) -> usize {
        self.meta.max_window_vars
    }

    /// Maximum edge count across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_edges(&self) -> usize {
        self.meta.max_window_edges
    }

    /// Maximum check-node degree across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_check_degree(&self) -> usize {
        self.meta.max_window_check_degree
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::Protograph;
    use fgf::binary::Polynomial;
    use fgf::{Elem, FieldElem, FiniteField};

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;

    fn coupled_binary(length: usize, boundary: CouplingBoundary) -> SpatialCode<BinaryCode> {
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1)]).unwrap();
        let b2 = Protograph::<()>::from_entries(1, 2, &[(0, 1, 0)]).unwrap();
        SpatialCode::couple_binary(&[b0, b1, b2], length, 2, boundary).unwrap()
    }

    #[test]
    fn boundary_and_width_validation() {
        let tb = coupled_binary(4, CouplingBoundary::TailBiting);
        assert_eq!(
            BinaryWindowPlan::new(&tb, 3).unwrap_err(),
            Error::UnsupportedWindowBoundary
        );

        let term = coupled_binary(5, CouplingBoundary::Terminated);
        assert_eq!(
            BinaryWindowPlan::new(&term, 0).unwrap_err(),
            Error::InvalidWindow {
                width: 0,
                memory: 2
            }
        );
        assert_eq!(
            BinaryWindowPlan::new(&term, 2).unwrap_err(),
            Error::InvalidWindow {
                width: 2,
                memory: 2
            }
        );

        // When width >= coupling_length, width <= memory is allowed.
        let short_term = coupled_binary(2, CouplingBoundary::Terminated);
        assert_eq!(
            BinaryWindowPlan::new(&short_term, 1).unwrap_err(),
            Error::InvalidWindow {
                width: 1,
                memory: 2
            }
        );
        let full = BinaryWindowPlan::new(&short_term, 2).unwrap();
        assert_eq!(full.width(), 2);
        assert_eq!(full.coupling_length(), 2);
        assert_eq!(full.memory(), 2);
        assert_eq!(full.section_variables(), 4);
        assert_eq!(full.template_count(), 2);

        let wide = BinaryWindowPlan::new(&short_term, 8).unwrap();
        assert_eq!(wide.width(), 8);
        assert_eq!(wide.template_count(), 2);
        assert!(wide.max_window_variables() >= 4);
        assert!(wide.max_window_edges() > 0);
        assert!(wide.max_window_check_degree() >= 2);
    }

    #[test]
    fn full_graph_deduplication_never_aliases_distinct_equal_shape_graphs() {
        // L = 5, mu = 1, lift = 2, width = 2:
        // Step t = 0: local_vars = 8, checks = 4, edges = 6, degrees [1, 1, 2, 2].
        // Step t = 1 and t = 2: local_vars = 12, checks = 4, edges = 8, identical -> deduplicated.
        // Step t = 3 (flush): local_vars = 12, checks = 6, edges = 10.
        // Step t = 4: local_vars = 8, checks = 4, edges = 6, degrees [2, 2, 1, 1].
        // t = 0 and t = 4 share (vars, checks, edges, max_deg) yet differ structurally!
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 1, 0)]).unwrap();
        let bin =
            SpatialCode::couple_binary(&[b0, b1], 5, 2, CouplingBoundary::Terminated).unwrap();
        let bin_plan = BinaryWindowPlan::new(&bin, 2).unwrap();
        assert_eq!(bin_plan.template_count(), 4);
        assert_eq!(bin_plan.meta().steps()[0].template_idx, 0);
        assert_eq!(bin_plan.meta().steps()[1].template_idx, 1);
        assert_eq!(bin_plan.meta().steps()[2].template_idx, 1);
        assert_eq!(bin_plan.meta().steps()[3].template_idx, 2);
        assert_eq!(bin_plan.meta().steps()[4].template_idx, 3);
        assert_ne!(bin_plan.templates()[0], bin_plan.templates()[3]);

        let w1 = Weighted::new(Elem::<Gf4>::ONE).unwrap();
        let w2 = Weighted::new(Elem::<Gf4>::from_index(2).unwrap()).unwrap();
        let wb0 =
            Protograph::<Weighted<Gf4>>::from_weighted_entries(1, 2, &[(0, 0, 0, w1)]).unwrap();
        let wb1 =
            Protograph::<Weighted<Gf4>>::from_weighted_entries(1, 2, &[(0, 1, 0, w2)]).unwrap();
        let q_tb = SpatialCode::couple_weighted(
            &[wb0.clone(), wb1.clone()],
            5,
            2,
            CouplingBoundary::TailBiting,
        )
        .unwrap();
        assert_eq!(
            QaryWindowPlan::new(&q_tb, 2).unwrap_err(),
            Error::UnsupportedWindowBoundary
        );
        let q =
            SpatialCode::couple_weighted(&[wb0, wb1], 5, 2, CouplingBoundary::Terminated).unwrap();
        assert_eq!(
            QaryWindowPlan::new(&q, 1).unwrap_err(),
            Error::InvalidWindow {
                width: 1,
                memory: 1
            }
        );
        let q_plan = QaryWindowPlan::new(&q, 2).unwrap();
        assert_eq!(q_plan.width(), 2);
        assert_eq!(q_plan.coupling_length(), 5);
        assert_eq!(q_plan.memory(), 1);
        assert_eq!(q_plan.section_variables(), 4);
        assert_eq!(q_plan.template_count(), 4);
        assert_eq!(q_plan.max_window_variables(), 12);
        assert_eq!(q_plan.max_window_edges(), 10);
        assert_eq!(q_plan.max_window_check_degree(), 2);
    }

    #[test]
    fn empty_check_window_step_and_empty_b0_sections() {
        let empty = Protograph::<()>::from_entries(1, 2, &[]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();

        // All-empty components yield zero-check templates (`has_active_checks == false`).
        let all_empty = SpatialCode::couple_binary(
            &[empty.clone(), empty.clone()],
            3,
            2,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        let empty_plan = BinaryWindowPlan::new(&all_empty, 2).unwrap();
        assert!(
            empty_plan
                .meta()
                .steps()
                .iter()
                .all(|s| !s.has_active_checks)
        );

        // B_0 empty, B_1 non-empty: check section 0 is empty while window 0 pulls check section 1.
        let b0_empty =
            SpatialCode::couple_binary(&[empty, b1], 3, 2, CouplingBoundary::Terminated).unwrap();
        let b0_empty_plan = BinaryWindowPlan::new(&b0_empty, 2).unwrap();
        assert!(
            b0_empty_plan
                .meta()
                .steps()
                .iter()
                .all(|s| s.has_active_checks)
        );
    }
}
