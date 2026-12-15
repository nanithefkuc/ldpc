use super::binary::{BinaryDecoder, to_bp_report};
use super::outcome::BpReport;
use crate::alloc_util::{alloc_boxed_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use bp_engine::DecodeReport;
use bp_engine::binary::SingleParityAlgorithm;
use fgf::Elem;
use linear_code::code::Gf1;
use softmetric::llr::Llr;

/// Reusable transactional batch workspace for [`decode_batch_into`].
///
/// Owns per-frame engine workspaces plus staging buffers so any mid-batch
/// failure leaves caller outputs and reports completely untouched.
#[derive(Debug, Clone)]
pub struct BatchWorkspace<L: Llr> {
    workspaces: Box<[bp_engine::binary::Workspace<L>]>,
    staged_hard: Box<[u8]>,
    staged_reports: Box<[DecodeReport]>,
    variables: usize,
    edges: usize,
    max_check_degree: usize,
    has_sp_scratch: bool,
}

impl<L: Llr> BatchWorkspace<L> {
    /// Allocates a batch workspace sized for `frames` frames compatible with `decoder`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `frames * n` overflows `usize`, or
    /// [`Error::Allocation`] / [`Error::BeliefPropagation`] if any heap
    /// reservation fails.
    pub fn new(decoder: &BinaryDecoder<'_, L>, frames: usize) -> Result<Self, Error> {
        let code = decoder.code();
        let vars = code.variable_count();
        let edges = code.edge_count();
        let max_check_degree = code.graph().max_check_degree() as usize;
        let has_sp_scratch = matches!(
            decoder.check().algorithm(),
            SingleParityAlgorithm::SumProduct { .. }
        );
        let slab_len = frames.checked_mul(vars).ok_or(Error::Capacity {
            rows: frames,
            cols: vars,
        })?;
        let mut workspaces = try_reserve_vec::<bp_engine::binary::Workspace<L>>(frames)?;
        for _ in 0..frames {
            workspaces.push(decoder.inner().workspace::<L>()?);
        }
        let staged_hard = alloc_boxed_filled(slab_len, 0u8)?;
        let staged_reports = alloc_boxed_filled(
            frames,
            DecodeReport {
                iterations: 0,
                satisfied_checks: 0,
                converged: false,
            },
        )?;
        Ok(Self {
            workspaces: workspaces.into_boxed_slice(),
            staged_hard,
            staged_reports,
            variables: vars,
            edges,
            max_check_degree,
            has_sp_scratch,
        })
    }

    /// Number of batch frames prepared in this workspace.
    #[inline]
    #[must_use]
    pub const fn frames(&self) -> usize {
        self.staged_reports.len()
    }

    /// Configured mother-codeword variable count per frame.
    #[inline]
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.variables
    }

    /// Configured active graph edge count per frame.
    #[inline]
    #[must_use]
    pub const fn edges(&self) -> usize {
        self.edges
    }

    /// Maximum check degree accommodated per frame without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    /// Clears all per-frame workspaces and staging buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        for ws in &mut self.workspaces {
            ws.reset();
        }
        self.staged_hard.fill(0);
        self.staged_reports.fill(DecodeReport {
            iterations: 0,
            satisfied_checks: 0,
            converged: false,
        });
    }
}

#[track_caller]
fn validate_batch_inputs<L: Llr>(
    op: &str,
    decoder: &BinaryDecoder<'_, L>,
    observations: &[L],
    out: &[Elem<Gf1>],
    reports: &[BpReport],
    workspace: &BatchWorkspace<L>,
) {
    let code = decoder.code();
    let vars = code.variable_count();
    let edges = code.edge_count();
    let max_deg = code.graph().max_check_degree() as usize;
    let needs_sp = matches!(
        decoder.check().algorithm(),
        SingleParityAlgorithm::SumProduct { .. }
    );
    assert!(
        workspace.variables == vars
            && workspace.edges == edges
            && workspace.max_check_degree >= max_deg
            && (!needs_sp || workspace.has_sp_scratch),
        "{op}: batch workspace (vars={}, edges={}, max_check_degree={}, sum_product_scratch={}) is incompatible with decoder (vars={vars}, edges={edges}, max_check_degree={max_deg}, needs_sum_product_scratch={needs_sp})",
        workspace.variables,
        workspace.edges,
        workspace.max_check_degree,
        workspace.has_sp_scratch,
    );
    let frames = workspace.frames();
    assert_eq!(
        reports.len(),
        frames,
        "{op}: reports length {} does not match workspace frame count {frames}",
        reports.len()
    );
    let expected_slab = workspace.staged_hard.len();
    assert_eq!(
        observations.len(),
        expected_slab,
        "{op}: observations length {} does not match frames * n ({frames} * {vars} = {expected_slab})",
        observations.len()
    );
    assert_eq!(
        out.len(),
        expected_slab,
        "{op}: out length {} does not match frames * n ({frames} * {vars} = {expected_slab})",
        out.len()
    );
}

fn commit_batch_outputs(
    active_checks: u32,
    staged_hard: &[u8],
    staged_reports: &[DecodeReport],
    out: &mut [Elem<Gf1>],
    reports: &mut [BpReport],
) {
    for (dst, &bit) in out.iter_mut().zip(staged_hard) {
        *dst = if bit == 0 {
            Elem::<Gf1>::ZERO
        } else {
            Elem::<Gf1>::ONE
        };
    }
    for (dst, &src) in reports.iter_mut().zip(staged_reports) {
        *dst = to_bp_report(active_checks, src);
    }
}

/// Decodes a flat `frames * n` slab of channel LLRs serially into `out` and `reports`.
///
/// Transactional across the entire batch: stages hard bits and engine reports
/// inside `workspace`, committing to `out` and `reports` only if every frame
/// completes without an error.
///
/// # Errors
///
/// Returns [`Error::BeliefPropagation`] if any frame encounters mid-decode
/// contradictory `±INFINITY` evidence. On error, `out` and `reports` are left
/// untouched.
///
/// # Panics
///
/// Panics if `workspace` is incompatible with `decoder`, or if `observations`,
/// `out`, or `reports` lengths disagree with `workspace.frames()` and
/// `decoder.code().variable_count()`.
#[track_caller]
pub fn decode_batch_into<L: Llr>(
    decoder: &BinaryDecoder<'_, L>,
    observations: &[L],
    out: &mut [Elem<Gf1>],
    reports: &mut [BpReport],
    workspace: &mut BatchWorkspace<L>,
) -> Result<(), Error> {
    validate_batch_inputs(
        "decode_batch_into",
        decoder,
        observations,
        out,
        reports,
        workspace,
    );
    bp_engine::binary::decode_batch_into(
        decoder.inner(),
        observations,
        &mut workspace.workspaces,
        &mut workspace.staged_hard,
        &mut workspace.staged_reports,
    )?;
    commit_batch_outputs(
        decoder.code().graph().check_count(),
        &workspace.staged_hard,
        &workspace.staged_reports,
        out,
        reports,
    );
    Ok(())
}

/// Decodes a flat `frames * n` slab of channel LLRs in parallel using Rayon.
///
/// Produces bit-for-bit identical decisions and reports to
/// [`decode_batch_into`] and upholds the same transactional guarantee: on any
/// error, caller `out` and `reports` remain untouched.
///
/// # Errors
///
/// Returns [`Error::BeliefPropagation`] if any frame encounters mid-decode
/// contradictory `±INFINITY` evidence.
///
/// # Panics
///
/// Panics if `workspace` is incompatible with `decoder`, or if `observations`,
/// `out`, or `reports` lengths disagree with `workspace.frames()` and
/// `decoder.code().variable_count()`.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[track_caller]
pub fn decode_batch_par_into<L: Llr>(
    decoder: &BinaryDecoder<'_, L>,
    observations: &[L],
    out: &mut [Elem<Gf1>],
    reports: &mut [BpReport],
    workspace: &mut BatchWorkspace<L>,
) -> Result<(), Error> {
    validate_batch_inputs(
        "decode_batch_par_into",
        decoder,
        observations,
        out,
        reports,
        workspace,
    );
    bp_engine::binary::decode_batch_par_into(
        decoder.inner(),
        observations,
        &mut workspace.workspaces,
        &mut workspace.staged_hard,
        &mut workspace.staged_reports,
    )?;
    commit_batch_outputs(
        decoder.code().graph().check_count(),
        &workspace.staged_hard,
        &workspace.staged_reports,
        out,
        reports,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::BinaryCode;
    use alloc::vec;
    use bp_engine::binary::SingleParity;
    use bp_engine::{DecodeError, Schedule};

    fn rep_code_3() -> BinaryCode {
        BinaryCode::from_csr(3, &[0, 2, 4], &[0, 1, 1, 2]).unwrap()
    }

    #[test]
    fn serial_batch_decode_and_transactional_failure_rollback() {
        let code = rep_code_3();
        let dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::sum_product(), Schedule::Flooding, 8)
                .unwrap();
        let mut ws = BatchWorkspace::new(&dec, 3).unwrap();
        assert_eq!(ws.frames(), 3);
        assert_eq!(ws.variables(), 3);
        assert_eq!(ws.edges(), 4);
        assert_eq!(ws.max_check_degree(), 2);

        // Frame 0: all-zero with weak error on coord 2.
        // Frame 1: all-one codeword.
        // Frame 2: tentative (0 iterations on conflicting finite signs).
        let obs = [
            3.0f32, 3.0, -0.5, //
            -3.0, -3.0, -3.0, //
            4.0, 4.0, 4.0, //
        ];
        let mut out = [Elem::<Gf1>::ZERO; 9];
        let sentinel_report = BpReport {
            iterations: 99,
            satisfied_checks: 99,
            active_checks: 99,
            converged: false,
        };
        let mut reports = [sentinel_report; 3];
        decode_batch_into(&dec, &obs, &mut out, &mut reports, &mut ws).unwrap();
        assert_eq!(
            out,
            [
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
            ]
        );
        assert!(reports[0].converged);
        assert_eq!(reports[0].active_checks, 2);
        assert!(reports[1].converged);
        assert!(reports[2].converged);

        // Now frame 0 succeeds, frame 1 hits EmptySupport -> out & reports must stay untouched!
        let sentinel_word = [Elem::<Gf1>::ONE; 9];
        let mut out_tx = sentinel_word;
        let mut reports_tx = [sentinel_report; 3];
        let bad_obs = [
            3.0f32,
            3.0,
            3.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            3.0,
            3.0,
            3.0,
        ];
        let err =
            decode_batch_into(&dec, &bad_obs, &mut out_tx, &mut reports_tx, &mut ws).unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(out_tx, sentinel_word);
        assert_eq!(reports_tx, [sentinel_report; 3]);

        ws.reset();
        let mut ws_empty = BatchWorkspace::new(&dec, 0).unwrap();
        assert_eq!(ws_empty.frames(), 0);
        let mut empty_out = vec![];
        let mut empty_reports = vec![];
        decode_batch_into(&dec, &[], &mut empty_out, &mut empty_reports, &mut ws_empty).unwrap();
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_batch_matches_serial_and_is_transactional() {
        let code = rep_code_3();
        let dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::sum_product(), Schedule::Layered, 8)
                .unwrap();
        let mut ws_ser = BatchWorkspace::new(&dec, 2).unwrap();
        let mut ws_par = BatchWorkspace::new(&dec, 2).unwrap();
        let obs = [3.0f32, -0.4, 3.0, -3.0, -3.0, 0.2];
        let mut out_ser = [Elem::<Gf1>::ZERO; 6];
        let mut out_par = [Elem::<Gf1>::ZERO; 6];
        let init_r = BpReport {
            iterations: 7,
            satisfied_checks: 1,
            active_checks: 2,
            converged: false,
        };
        let mut rep_ser = [init_r; 2];
        let mut rep_par = [init_r; 2];
        decode_batch_into(&dec, &obs, &mut out_ser, &mut rep_ser, &mut ws_ser).unwrap();
        decode_batch_par_into(&dec, &obs, &mut out_par, &mut rep_par, &mut ws_par).unwrap();
        assert_eq!(out_par, out_ser);
        assert_eq!(rep_par, rep_ser);

        let sentinel_out = [Elem::<Gf1>::ONE; 6];
        let mut out_fail = sentinel_out;
        let mut rep_fail = [init_r; 2];
        let bad_obs = [3.0, 3.0, 3.0, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        let err = decode_batch_par_into(&dec, &bad_obs, &mut out_fail, &mut rep_fail, &mut ws_par)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(out_fail, sentinel_out);
        assert_eq!(rep_fail, [init_r; 2]);
    }

    #[test]
    #[should_panic(
        expected = "decode_batch_into: observations length 4 does not match frames * n (2 * 3 = 6)"
    )]
    fn batch_panics_on_observations_length_mismatch() {
        let code = rep_code_3();
        let dec = BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Flooding, 4)
            .unwrap();
        let mut ws = BatchWorkspace::new(&dec, 2).unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 6];
        let mut reports = [BpReport {
            iterations: 0,
            satisfied_checks: 0,
            active_checks: 2,
            converged: false,
        }; 2];
        let _ = decode_batch_into(&dec, &[1.0; 4], &mut out, &mut reports, &mut ws);
    }

    #[test]
    #[should_panic(
        expected = "decode_batch_into: reports length 1 does not match workspace frame count 2"
    )]
    fn batch_panics_on_reports_length_mismatch() {
        let code = rep_code_3();
        let dec = BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Flooding, 4)
            .unwrap();
        let mut ws = BatchWorkspace::new(&dec, 2).unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 6];
        let mut reports = [BpReport {
            iterations: 0,
            satisfied_checks: 0,
            active_checks: 2,
            converged: false,
        }; 1];
        let _ = decode_batch_into(&dec, &[1.0; 6], &mut out, &mut reports, &mut ws);
    }

    #[test]
    #[should_panic(expected = "decode_batch_into: batch workspace")]
    fn batch_panics_on_incompatible_workspace() {
        let code = rep_code_3();
        let min_sum_dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Flooding, 4)
                .unwrap();
        let sp_dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::sum_product(), Schedule::Flooding, 4)
                .unwrap();
        let mut ws = BatchWorkspace::new(&min_sum_dec, 0).unwrap();
        let mut out = [];
        let mut reports = [];
        let _ = decode_batch_into(&sp_dec, &[], &mut out, &mut reports, &mut ws);
    }
}
