//! Standalone permissive-competitor comparison harness for `ldpc`.
//!
//! Uses `#![deny(unsafe_code)]` with per-item `#[allow(unsafe_code)]` and
//! `SINCE–THUS` safety proofs strictly on the pinned AFF3CT C++17 FFI boundary.

#![deny(unsafe_code)]

use core::ffi::c_void;
use core::num::NonZeroU32;
use core::ptr::NonNull;

use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use fgf::binary::{BinaryField, Polynomial, RS};
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FieldElem, FiniteField};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use ldpc::code::{BinaryCode, Certified, WeightedCode, bits_to_word_into};
use ldpc::component::{ComponentDecoder, GeneralizedCode, LocalCode};
use ldpc::construction::{
    CouplingBoundary, Protograph, SpatialCode, peg_weighted, wifi_802_11n_rate_half,
};
use ldpc::decode::{
    BatchWorkspace, BinaryDecoder, BpReport, QaryDecoder, decode_batch_into, decode_batch_par_into,
};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::rate::BinaryHarq;
use ldpc::recover::{BinaryRecoveryPlan, WeightedRecoveryPlan};
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan};
use ldpc_toolbox::decoder::arithmetic::Tanhf32;
use ldpc_toolbox::decoder::{flooding, horizontal_layered};
use ldpc_toolbox::encoder::Encoder as ToolboxEncoder;
use ldpc_toolbox::gf2::GF2;
use ldpc_toolbox::sparse::SparseMatrix;
use linear_code::code::{Code, Dimension, Gf1, Membership};
use ndarray::Array1;
use num_traits::{One, Zero};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::channel::awgn_llr_into;
use softmetric::qary::QarySlab;
use softmetric::quantize::UniformQuantizer;
use syndrome::qc_ldpc::{QcLdpcDecoder, QcLdpcEncoder};
use syndrome::quantize::{QuantParams, quantize_llr_i16};
use syndrome::wifi_ldpc_tables::{wifi_ldpc_decoder, wifi_ldpc_encoder};
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, Seed};

pub const LDPC_VERSION: &str = env!("LDPC_VERSION");
pub const AFF3CT_REVISION: &str = env!("AFF3CT_REVISION");

pub type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
pub type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;

pub const WIFI_Z: usize = 27;
pub const WIFI_VARS: usize = 24 * WIFI_Z;
pub const WIFI_INFO: usize = 12 * WIFI_Z;
pub const WIFI_CHECKS: usize = 12 * WIFI_Z;
pub const WIFI_MAX_ITE: usize = 15;
pub const WIFI_OMS_BETA: f32 = 0.25;
pub const WIFI_I8_SCALE: f32 = 4.0;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn ldpc_aff3ct_ctx_new(
        n_vars: usize,
        n_checks: usize,
        n_edges: usize,
        chk_offsets: *const u32,
        chk_vars: *const u32,
        var_offsets: *const u32,
        var_edges: *const u32,
        max_deg: u32,
    ) -> *mut c_void;
    fn ldpc_aff3ct_ctx_free(ctx: *mut c_void);
    fn ldpc_aff3ct_layered_oms_i8(
        ctx: *mut c_void,
        ch_llr: *const i8,
        max_ite: u32,
        offset: i8,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn ldpc_aff3ct_layered_oms_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        offset: f32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn ldpc_aff3ct_layered_spa_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn ldpc_aff3ct_flooding_spa_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
}

/// Owned C ABI wrapper around AFF3CT `v4.8.0` header-only check-node rules.
pub struct Aff3ctBridge {
    ptr: NonNull<c_void>,
    vars: usize,
}

impl Aff3ctBridge {
    /// Constructs an AFF3CT CSR context matching `graph`.
    pub fn new(graph: &TannerGraph) -> Self {
        let checks = graph.check_count() as usize;
        let vars = graph.variable_count() as usize;
        let edges = graph.edge_count() as usize;
        let mut chk_offsets = Vec::with_capacity(checks + 1);
        let mut chk_vars = Vec::with_capacity(edges);
        chk_offsets.push(0);
        for c in 0..graph.check_count() {
            chk_vars.extend_from_slice(graph.check_neighbors(c).unwrap());
            chk_offsets.push(chk_vars.len() as u32);
        }
        let mut var_offsets = Vec::with_capacity(vars + 1);
        let mut var_edges = Vec::with_capacity(edges);
        var_offsets.push(0);
        for v in 0..graph.variable_count() {
            for &eid in graph.variable_edges(v).unwrap() {
                var_edges.push(eid.get());
            }
            var_offsets.push(var_edges.len() as u32);
        }
        // SAFETY:
        // FFI PRECONDITIONS
        // SINCE: `chk_offsets` has `checks + 1` elements, `chk_vars` has `edges`
        //        elements, `var_offsets` has `vars + 1` elements, and `var_edges`
        //        has `edges` elements, matching `n_vars`, `n_checks`, and `n_edges`.
        // THUS: `ldpc_aff3ct_ctx_new` reads strictly within live slice bounds and
        //       returns either null (checked immediately below) or an owned handle.
        #[allow(unsafe_code)]
        let raw = unsafe {
            ldpc_aff3ct_ctx_new(
                vars,
                checks,
                edges,
                chk_offsets.as_ptr(),
                chk_vars.as_ptr(),
                var_offsets.as_ptr(),
                var_edges.as_ptr(),
                graph.max_check_degree(),
            )
        };
        let ptr = NonNull::new(raw).expect("ldpc_aff3ct_ctx_new returned null");
        Self { ptr, vars }
    }

    #[inline]
    pub fn layered_oms_i8(
        &mut self,
        channel: &[i8],
        max_ite: u32,
        offset: i8,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        assert_eq!(channel.len(), self.vars);
        assert_eq!(out_hard.len(), self.vars);
        // SAFETY:
        // FFI MEMORY SAFETY & ALIASING
        // SINCE: `self.ptr` is a live `Aff3ctLdpcContext` exclusively borrowed via
        //        `&mut self`, and both `channel` and `out_hard` have asserted length `self.vars`.
        // THUS: C++ reads `channel[..vars]` and writes disjoint `out_hard[..vars]`.
        #[allow(unsafe_code)]
        unsafe {
            ldpc_aff3ct_layered_oms_i8(
                self.ptr.as_ptr(),
                channel.as_ptr(),
                max_ite,
                offset,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn layered_oms_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        offset: f32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        assert_eq!(channel.len(), self.vars);
        assert_eq!(out_hard.len(), self.vars);
        // SAFETY:
        // FFI MEMORY SAFETY & ALIASING
        // SINCE: `self.ptr` is uniquely borrowed and `channel` / `out_hard`
        //        are disjoint valid slices of length `self.vars`.
        // THUS: `ldpc_aff3ct_layered_oms_f32` cannot overrun or race.
        #[allow(unsafe_code)]
        unsafe {
            ldpc_aff3ct_layered_oms_f32(
                self.ptr.as_ptr(),
                channel.as_ptr(),
                max_ite,
                offset,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn layered_spa_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        assert_eq!(channel.len(), self.vars);
        assert_eq!(out_hard.len(), self.vars);
        // SAFETY:
        // FFI MEMORY SAFETY & ALIASING
        // SINCE: `self.ptr` is uniquely borrowed and `channel` / `out_hard`
        //        are disjoint valid slices of length `self.vars`.
        // THUS: `ldpc_aff3ct_layered_spa_f32` accesses only valid elements.
        #[allow(unsafe_code)]
        unsafe {
            ldpc_aff3ct_layered_spa_f32(
                self.ptr.as_ptr(),
                channel.as_ptr(),
                max_ite,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn flooding_spa_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        assert_eq!(channel.len(), self.vars);
        assert_eq!(out_hard.len(), self.vars);
        // SAFETY:
        // FFI MEMORY SAFETY & ALIASING
        // SINCE: `self.ptr` is uniquely borrowed and `channel` / `out_hard`
        //        are disjoint valid slices of length `self.vars`.
        // THUS: `ldpc_aff3ct_flooding_spa_f32` accesses only valid elements.
        #[allow(unsafe_code)]
        unsafe {
            ldpc_aff3ct_flooding_spa_f32(
                self.ptr.as_ptr(),
                channel.as_ptr(),
                max_ite,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }
}

impl Drop for Aff3ctBridge {
    fn drop(&mut self) {
        // SAFETY:
        // OWNED RESOURCE LIFETIME
        // SINCE: `self.ptr` was returned non-null by `ldpc_aff3ct_ctx_new`, is
        //        non-aliased inside `Aff3ctBridge`, and is freed at most once on drop.
        // THUS: freeing `self.ptr` via `ldpc_aff3ct_ctx_free` is sound.
        #[allow(unsafe_code)]
        unsafe {
            ldpc_aff3ct_ctx_free(self.ptr.as_ptr());
        }
    }
}

pub fn build_ldpc_toolbox_matrix(code: &BinaryCode) -> SparseMatrix {
    let graph = code.graph();
    let mut h = SparseMatrix::new(
        graph.check_count() as usize,
        graph.variable_count() as usize,
    );
    for c in 0..graph.check_count() {
        for &v in graph.check_neighbors(c).unwrap() {
            h.insert(c as usize, v as usize);
        }
    }
    h
}

pub fn deterministic_bits_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

pub fn deterministic_bits_gf1(len: usize, seed: u64) -> Vec<Elem<Gf1>> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len)
        .map(|_| {
            if (rng.next_u64() & 1) == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            }
        })
        .collect()
}

pub struct WifiFrameSet {
    pub codeword: Vec<u8>,
    pub f32_frames: Vec<Vec<f32>>,
    pub f64_frames: Vec<Vec<f64>>,
    pub ldpc_i8_frames: Vec<Vec<i8>>,
    pub syn_i16_frames: Vec<Vec<i16>>,
    pub aff_i8_frames: Vec<Vec<i8>>,
}

pub fn make_wifi_frames(
    wifi: &Certified<BinaryCode>,
    count: usize,
    seed_base: u64,
    sigma: f32,
) -> WifiFrameSet {
    let sys_info: Vec<usize> = (0..WIFI_INFO).collect();
    let enc = BinaryEncoder::systematic(wifi, &sys_info).unwrap();
    let mut enc_ws = enc.workspace().unwrap();
    let msg = deterministic_bits_u8(WIFI_INFO, 0x5749_4649_4D53_4731);
    let mut codeword = vec![0u8; WIFI_VARS];
    enc.encode_bits_into(&msg, &mut codeword, &mut enc_ws)
        .unwrap();

    let master = Seed::new(seed_base);
    let q8 = UniformQuantizer::<i8>::new(WIFI_I8_SCALE);
    let mut f32_frames = Vec::with_capacity(count);
    let mut f64_frames = Vec::with_capacity(count);
    let mut ldpc_i8_frames = Vec::with_capacity(count);
    let mut syn_i16_frames = Vec::with_capacity(count);
    let mut aff_i8_frames = Vec::with_capacity(count);

    for idx in 0..count {
        let mut ch = BiAwgn::new(
            master.frame(FrameAddress {
                link: 0,
                frame: idx as u64,
            }),
            sigma,
        )
        .unwrap();
        let received = ch.apply(Bits::unpacked(&codeword)).unwrap();
        let mut f32_buf = vec![0.0f32; WIFI_VARS];
        awgn_llr_into(&received, ch.variance(), &mut f32_buf);
        let f64_buf: Vec<f64> = f32_buf.iter().map(|&v| f64::from(v)).collect();
        let init_errors = f32_buf
            .iter()
            .zip(&codeword)
            .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
            .count();
        assert!(init_errors >= 4, "frame {idx} must need real BP iterations");

        let mut ldpc_i8 = vec![0i8; WIFI_VARS];
        q8.quantize_into(&f32_buf, &mut ldpc_i8);

        let mut syn_i16 = vec![0i16; WIFI_VARS];
        quantize_llr_i16(&f32_buf, &mut syn_i16, WIFI_I8_SCALE);

        let mut aff_i8 = vec![0i8; WIFI_VARS];
        syndrome::quantize::quantize_llr(&f32_buf, &mut aff_i8, WIFI_I8_SCALE);

        f32_frames.push(f32_buf);
        f64_frames.push(f64_buf);
        ldpc_i8_frames.push(ldpc_i8);
        syn_i16_frames.push(syn_i16);
        aff_i8_frames.push(aff_i8);
    }

    WifiFrameSet {
        codeword,
        f32_frames,
        f64_frames,
        ldpc_i8_frames,
        syn_i16_frames,
        aff_i8_frames,
    }
}

const LAB_STICC_ROWS: [[(u64, u8); 4]; 8] = [
    [(3, 0), (6, 8), (9, 172), (15, 183)],
    [(3, 8), (4, 0), (8, 172), (14, 183)],
    [(1, 8), (5, 172), (6, 0), (13, 183)],
    [(0, 8), (7, 172), (10, 183), (15, 0)],
    [(2, 183), (8, 0), (10, 8), (13, 172)],
    [(0, 0), (5, 8), (11, 183), (14, 172)],
    [(1, 0), (4, 172), (7, 8), (12, 183)],
    [(2, 0), (9, 183), (11, 8), (12, 172)],
];

struct LabSticcK64<F>(core::marker::PhantomData<fn() -> F>);

impl<F: BinaryField + fgf::HasGenerator> fgraph::generate::NeighborGen for LabSticcK64<F> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut fgraph::generate::NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let row = LAB_STICC_ROWS
            .get(usize::try_from(check.get()).unwrap_or(usize::MAX))
            .ok_or(GraphError::CheckOutOfRange {
                check: check.get(),
                rows: LAB_STICC_ROWS.len() as u64,
            })?;
        for &(variable, exponent) in row {
            let coefficient = Elem::<F>::GENERATOR.pow(u128::from(exponent));
            out.push(VarId::new(variable), Weighted::new(coefficient).unwrap());
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        4
    }
}

pub fn build_labsticc_code() -> WeightedCode<Gf256Rs> {
    let g = WeightedTannerGraph::<Gf256Rs>::from_generator(
        &LabSticcK64(core::marker::PhantomData),
        16,
        8,
    )
    .unwrap();
    WeightedCode::from_graph(g)
}

pub fn make_labsticc_frame(sigma: f32) -> QarySlab<Gf256Rs> {
    let mut ch = BiAwgn::new(Seed::new(0x4E42_4C44_5043_4B11).stream(0), sigma).unwrap();
    let zero_bits = [0u8; 16 * 8];
    let received = ch.apply(Bits::unpacked(&zero_bits)).unwrap();
    let mut bit_llrs = [0.0f32; 16 * 8];
    awgn_llr_into(&received, ch.variance(), &mut bit_llrs);

    let mut slab = QarySlab::<Gf256Rs>::uniform(16).unwrap();
    let mut log_likelihoods = vec![0.0f32; 256];
    let mut view = slab.as_view_mut();
    for var in 0..16 {
        let var_llrs = &bit_llrs[var * 8..(var + 1) * 8];
        for (sym, slot) in log_likelihoods.iter_mut().enumerate() {
            *slot = var_llrs
                .iter()
                .enumerate()
                .filter(|&(bit, _)| sym & (1 << bit) != 0)
                .map(|(_, llr)| -*llr)
                .sum();
        }
        view.set_row_log_likelihoods(var, &log_likelihoods).unwrap();
    }
    slab
}

pub fn noisy_bpsk_llrs(bits: &[u8], sigma: f32, seed: u64) -> Vec<f32> {
    let mut ch = BiAwgn::new(Seed::new(seed).stream(0), sigma).unwrap();
    let received = ch.apply(Bits::unpacked(bits)).unwrap();
    let mut llrs = vec![0.0f32; bits.len()];
    awgn_llr_into(&received, ch.variance(), &mut llrs);
    llrs
}

pub fn noisy_gf16_slab(codeword: &[Elem<Gf16>], sigma: f32, seed: u64) -> QarySlab<Gf16> {
    let n = codeword.len();
    let mut cw_bits = Vec::with_capacity(n * 4);
    for &sym in codeword {
        let raw = usize::try_from(sym.to_index()).unwrap();
        for b in 0..4 {
            cw_bits.push(u8::from((raw >> b) & 1 != 0));
        }
    }
    let bit_llrs = noisy_bpsk_llrs(&cw_bits, sigma, seed);
    let order = Gf16::ORDER as usize;
    let mut raw_ll = vec![0.0f32; n * order];
    for var in 0..n {
        let var_llrs = &bit_llrs[var * 4..(var + 1) * 4];
        let row = &mut raw_ll[var * order..(var + 1) * order];
        for (sym, slot) in row.iter_mut().enumerate() {
            *slot = var_llrs
                .iter()
                .enumerate()
                .filter(|&(bit, _)| (sym >> bit) & 1 != 0)
                .map(|(_, llr)| -*llr)
                .sum();
        }
    }
    QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).unwrap()
}

pub fn sample_parity_erasures(n: usize, info_set: &[usize], count: usize, seed: u64) -> Vec<usize> {
    let parity: Vec<usize> = (0..n)
        .filter(|coord| info_set.binary_search(coord).is_err())
        .collect();
    let selected = PatternSampler::new(Seed::new(seed).stream(0)).support(parity.len(), count);
    let mut erased: Vec<usize> = selected.into_iter().map(|i| parity[i]).collect();
    erased.sort_unstable();
    erased
}

#[derive(Debug)]
pub struct VerificationReport {
    pub basis_vectors_verified: usize,
    pub oms_i8_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub oms_f32_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub spa_flood_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub spa_layer_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub labsticc_sp_report: BpReport,
    pub labsticc_ems_report: BpReport,
}

/// Runs end-to-end correctness & bit-exact competitor parity gates before timing.
pub fn verify_all() -> VerificationReport {
    let wifi = wifi_802_11n_rate_half();
    assert_eq!(wifi.length(), WIFI_VARS);
    assert_eq!(wifi.rank(), WIFI_CHECKS);
    assert_eq!(wifi.dimension(), WIFI_INFO);

    // 1. Bit-exact Wi-Fi (648, 324) encoder parity across all 324 basis vectors
    // plus 8 pseudo-random messages against syndrome and ldpc-toolbox.
    let sys_info: Vec<usize> = (0..WIFI_INFO).collect();
    let enc_sys = BinaryEncoder::systematic(&wifi, &sys_info).unwrap();
    let enc_def = BinaryEncoder::new(&wifi).unwrap();
    let mut enc_ws = enc_sys.workspace().unwrap();
    let mut def_ws = enc_def.workspace().unwrap();

    let syn_enc: QcLdpcEncoder = wifi_ldpc_encoder(WIFI_Z, 1, 2).unwrap();
    let ltb_h = build_ldpc_toolbox_matrix(wifi.inner());
    let ltb_enc = ToolboxEncoder::from_h(&ltb_h).unwrap();

    let mut msg_bits = vec![0u8; WIFI_INFO];
    let mut msg_elems = vec![Elem::<Gf1>::ZERO; WIFI_INFO];
    let mut cw_ldpc = vec![0u8; WIFI_VARS];
    let mut cw_ldpc_elem = vec![Elem::<Gf1>::ZERO; WIFI_VARS];
    let mut cw_def = vec![0u8; WIFI_VARS];
    let mut cw_syn = vec![0u8; WIFI_VARS];

    for basis_idx in 0..WIFI_INFO {
        msg_bits.fill(0);
        msg_bits[basis_idx] = 1;
        bits_to_word_into(&msg_bits, &mut msg_elems).unwrap();

        enc_sys
            .encode_bits_into(&msg_bits, &mut cw_ldpc, &mut enc_ws)
            .unwrap();
        enc_sys
            .encode_into(&msg_elems, &mut cw_ldpc_elem, &mut enc_ws)
            .unwrap();
        assert!(wifi.contains(&cw_ldpc_elem, &mut ()).unwrap());
        enc_def
            .encode_bits_into(&msg_bits, &mut cw_def, &mut def_ws)
            .unwrap();

        syn_enc.encode(&msg_bits, &mut cw_syn).unwrap();

        let ltb_msg = Array1::from_vec(
            msg_bits
                .iter()
                .map(|&b| if b == 0 { GF2::zero() } else { GF2::one() })
                .collect(),
        );
        let ltb_cw_arr = ltb_enc.encode(&ltb_msg);
        let cw_ltb: Vec<u8> = ltb_cw_arr
            .iter()
            .map(|&b| u8::from(b == GF2::one()))
            .collect();

        assert_eq!(
            cw_ldpc, cw_syn,
            "ldpc vs syndrome encoder mismatch on basis e_{basis_idx}"
        );
        assert_eq!(
            cw_ldpc, cw_ltb,
            "ldpc vs ldpc-toolbox encoder mismatch on basis e_{basis_idx}"
        );
    }

    for trial in 0..8u64 {
        let trial_msg = deterministic_bits_u8(WIFI_INFO, 0x454E_4331_0000 + trial);
        bits_to_word_into(&trial_msg, &mut msg_elems).unwrap();
        enc_sys
            .encode_bits_into(&trial_msg, &mut cw_ldpc, &mut enc_ws)
            .unwrap();
        syn_enc.encode(&trial_msg, &mut cw_syn).unwrap();
        let ltb_msg = Array1::from_vec(
            trial_msg
                .iter()
                .map(|&b| if b == 0 { GF2::zero() } else { GF2::one() })
                .collect(),
        );
        let cw_ltb: Vec<u8> = ltb_enc
            .encode(&ltb_msg)
            .iter()
            .map(|&b| u8::from(b == GF2::one()))
            .collect();
        assert_eq!(cw_ldpc, cw_syn);
        assert_eq!(cw_ldpc, cw_ltb);
    }

    // 2. Matched Wi-Fi (648, 324) BP decoder parity on noisy nonzero codeword frames.
    let frames = make_wifi_frames(&wifi, 4, 0x5749_4649_3634_3801, 0.72);
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite_u32 = WIFI_MAX_ITE as u32;

    let mut dec_ldpc_i8 = BinaryDecoder::<i8>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_ldpc_i8.set_early_termination(true);
    dec_ldpc_i8.set_syndrome_cadence(cadence1);
    let mut ws_i8 = dec_ldpc_i8.workspace().unwrap();

    let dec_syn: QcLdpcDecoder = wifi_ldpc_decoder(WIFI_Z, 1, 2, WIFI_OMS_BETA).unwrap();
    let quant = QuantParams {
        scale: WIFI_I8_SCALE,
        ..QuantParams::default()
    };
    let mut syn_app = vec![0i16; WIFI_VARS];
    let mut syn_edge_i8 = vec![0i8; dec_syn.required_edge_buffer()];
    let mut syn_scratch_i8 = vec![0i8; dec_syn.required_layer_buffer()];
    let mut aff_ctx = Aff3ctBridge::new(wifi.inner().graph());

    let mut out_ldpc = vec![0u8; WIFI_VARS];
    let mut out_syn = vec![0u8; WIFI_VARS];
    let mut out_aff = vec![0u8; WIFI_VARS];

    let mut oms_i8_ldpc = Vec::new();
    let mut oms_i8_syn = Vec::new();
    let mut oms_i8_aff = Vec::new();
    for f in 0..4 {
        let res = dec_ldpc_i8
            .decode_bits_into(&frames.ldpc_i8_frames[f], &mut out_ldpc, &mut ws_i8)
            .unwrap();
        assert!(
            res.is_verified() && out_ldpc == frames.codeword,
            "ldpc OMS i8 failed frame {f}"
        );
        oms_i8_ldpc.push(res.report().iterations);

        syn_app.copy_from_slice(&frames.syn_i16_frames[f]);
        let it_syn = dec_syn
            .decode_layered_offset_min_sum_i8(
                &mut syn_app,
                &mut syn_edge_i8,
                &mut syn_scratch_i8,
                &mut out_syn,
                WIFI_MAX_ITE,
                quant,
            )
            .unwrap();
        assert_eq!(
            out_syn, frames.codeword,
            "syndrome OMS i8 mismatch frame {f}"
        );
        oms_i8_syn.push(it_syn);

        let it_aff =
            aff_ctx.layered_oms_i8(&frames.aff_i8_frames[f], max_ite_u32, 1, true, &mut out_aff);
        assert_eq!(out_aff, frames.codeword, "aff3ct OMS i8 mismatch frame {f}");
        oms_i8_aff.push(it_aff);
    }

    let mut dec_ldpc_f32 = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(WIFI_OMS_BETA),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_ldpc_f32.set_early_termination(true);
    dec_ldpc_f32.set_syndrome_cadence(cadence1);
    let mut ws_f32 = dec_ldpc_f32.workspace().unwrap();
    let mut syn_llr = vec![0.0f32; WIFI_VARS];
    let mut syn_edge_f32 = vec![0.0f32; dec_syn.required_edge_buffer()];
    let mut syn_scratch_f32 = vec![0.0f32; dec_syn.required_layer_buffer()];

    let mut oms_f32_ldpc = Vec::new();
    let mut oms_f32_syn = Vec::new();
    let mut oms_f32_aff = Vec::new();
    for f in 0..4 {
        let res = dec_ldpc_f32
            .decode_bits_into(&frames.f32_frames[f], &mut out_ldpc, &mut ws_f32)
            .unwrap();
        assert!(
            res.is_verified() && out_ldpc == frames.codeword,
            "ldpc OMS f32 failed frame {f}"
        );
        oms_f32_ldpc.push(res.report().iterations);

        syn_llr.copy_from_slice(&frames.f32_frames[f]);
        let it_syn = dec_syn
            .decode_layered_offset_min_sum(
                &mut syn_llr,
                &mut syn_edge_f32,
                &mut syn_scratch_f32,
                &mut out_syn,
                WIFI_MAX_ITE,
            )
            .unwrap();
        assert_eq!(
            out_syn, frames.codeword,
            "syndrome OMS f32 mismatch frame {f}"
        );
        oms_f32_syn.push(it_syn);

        let it_aff = aff_ctx.layered_oms_f32(
            &frames.f32_frames[f],
            max_ite_u32,
            WIFI_OMS_BETA,
            true,
            &mut out_aff,
        );
        assert_eq!(
            out_aff, frames.codeword,
            "aff3ct OMS f32 mismatch frame {f}"
        );
        oms_f32_aff.push(it_aff);
    }

    let mut dec_spa_flood = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Flooding,
        max_ite_u32,
    )
    .unwrap();
    dec_spa_flood.set_early_termination(true);
    dec_spa_flood.set_syndrome_cadence(cadence1);
    let mut ws_spa_f32 = dec_spa_flood.workspace().unwrap();

    let mut ltb_flood = flooding::Decoder::new(ltb_h.clone(), Tanhf32::new());
    let mut spa_flood_ldpc = Vec::new();
    let mut spa_flood_ltb = Vec::new();
    let mut spa_flood_aff = Vec::new();
    for f in 0..4 {
        let res = dec_spa_flood
            .decode_bits_into(&frames.f32_frames[f], &mut out_ldpc, &mut ws_spa_f32)
            .unwrap();
        assert!(
            res.is_verified() && out_ldpc == frames.codeword,
            "ldpc Flooding SPA failed frame {f}"
        );
        spa_flood_ldpc.push(res.report().iterations);

        let ltb_out = ltb_flood
            .decode(&frames.f64_frames[f], WIFI_MAX_ITE)
            .unwrap();
        assert_eq!(
            ltb_out.codeword, frames.codeword,
            "ldpc-toolbox Flooding SPA mismatch frame {f}"
        );
        spa_flood_ltb.push(ltb_out.iterations);

        let it_aff =
            aff_ctx.flooding_spa_f32(&frames.f32_frames[f], max_ite_u32, true, &mut out_aff);
        assert_eq!(
            out_aff, frames.codeword,
            "aff3ct Flooding SPA mismatch frame {f}"
        );
        spa_flood_aff.push(it_aff);
    }

    let mut dec_spa_layer = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_spa_layer.set_early_termination(true);
    dec_spa_layer.set_syndrome_cadence(cadence1);

    let mut ltb_layer = horizontal_layered::Decoder::new(ltb_h, Tanhf32::new());
    let mut spa_layer_ldpc = Vec::new();
    let mut spa_layer_ltb = Vec::new();
    let mut spa_layer_aff = Vec::new();
    for f in 0..4 {
        let res = dec_spa_layer
            .decode_bits_into(&frames.f32_frames[f], &mut out_ldpc, &mut ws_spa_f32)
            .unwrap();
        assert!(
            res.is_verified() && out_ldpc == frames.codeword,
            "ldpc Layered SPA failed frame {f}"
        );
        spa_layer_ldpc.push(res.report().iterations);

        let ltb_out = ltb_layer
            .decode(&frames.f64_frames[f], WIFI_MAX_ITE)
            .unwrap();
        assert_eq!(
            ltb_out.codeword, frames.codeword,
            "ldpc-toolbox Layered SPA mismatch frame {f}"
        );
        spa_layer_ltb.push(ltb_out.iterations);

        let it_aff =
            aff_ctx.layered_spa_f32(&frames.f32_frames[f], max_ite_u32, true, &mut out_aff);
        assert_eq!(
            out_aff, frames.codeword,
            "aff3ct Layered SPA mismatch frame {f}"
        );
        spa_layer_aff.push(it_aff);
    }

    assert_eq!(oms_i8_ldpc, oms_i8_aff);
    assert_eq!(
        oms_i8_ldpc.iter().map(|&x| x as usize).collect::<Vec<_>>(),
        oms_i8_syn
    );
    assert_eq!(oms_f32_ldpc, oms_f32_aff);
    assert_eq!(
        oms_f32_ldpc.iter().map(|&x| x as usize).collect::<Vec<_>>(),
        oms_f32_syn
    );
    assert_eq!(
        spa_flood_ldpc,
        spa_flood_ltb
            .iter()
            .map(|&x| u32::try_from(x).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(spa_flood_ldpc, spa_flood_aff);
    assert_eq!(
        spa_layer_ldpc,
        spa_layer_ltb
            .iter()
            .map(|&x| u32::try_from(x).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(spa_layer_ldpc, spa_layer_aff);

    // 3. Self-baseline verification for domains without a permissive competitor.
    // 3a. Non-binary GF(256) Lab-STICC.
    let nb_code = build_labsticc_code();
    let nb_frame = make_labsticc_frame(0.45);
    let mut nb_sp =
        QaryDecoder::<Gf256Rs>::new(&nb_code, Algorithm::SumProduct, Schedule::Layered, 10)
            .unwrap();
    let mut nb_sp_ws = nb_sp.workspace().unwrap();
    let mut nb_hard = [Elem::<Gf256Rs>::ZERO; 16];
    let labsticc_sp_res = nb_sp
        .decode_soft_into(nb_frame.as_view(), &mut nb_hard, &mut nb_sp_ws)
        .unwrap();
    assert!(labsticc_sp_res.is_verified() && nb_hard.iter().all(|s| s.is_zero()));
    let _ = nb_sp.set_schedule(Schedule::Flooding);

    let nb_ems = QaryDecoder::<Gf256Rs>::new(
        &nb_code,
        Algorithm::ExtendedMinSum { retained: 16 },
        Schedule::Layered,
        10,
    )
    .unwrap();
    let mut nb_ems_ws = nb_ems.workspace().unwrap();
    let labsticc_ems_res = nb_ems
        .decode_soft_into(nb_frame.as_view(), &mut nb_hard, &mut nb_ems_ws)
        .unwrap();
    assert!(labsticc_ems_res.is_verified() && nb_hard.iter().all(|s| s.is_zero()));

    // 3b. GF(16) weighted PEG encode & decode.
    let gf16_deg = vec![3usize; 64];
    let gf16_code: WeightedCode<Gf16> = peg_weighted::<Gf16>(32, &gf16_deg, 0x4746_3136).unwrap();
    let gf16_cert = gf16_code.certify().unwrap();
    let gf16_enc = WeightedEncoder::new(&gf16_cert).unwrap();
    let mut gf16_enc_ws = gf16_enc.workspace().unwrap();
    let gf16_msg: Vec<Elem<Gf16>> = (0..gf16_cert.dimension())
        .map(|i| Elem::<Gf16>::from_index((i % 16) as u128).unwrap())
        .collect();
    let mut gf16_cw = vec![Elem::<Gf16>::ZERO; gf16_cert.length()];
    gf16_enc
        .encode_into(&gf16_msg, &mut gf16_cw, &mut gf16_enc_ws)
        .unwrap();
    assert!(gf16_cert.contains(&gf16_cw, &mut ()).unwrap());
    let gf16_slab = noisy_gf16_slab(&gf16_cw, 0.50, 0x4746_3136_0002);
    let gf16_dec =
        QaryDecoder::<Gf16>::new(&gf16_code, Algorithm::SumProduct, Schedule::Layered, 8).unwrap();
    let mut gf16_dec_ws = gf16_dec.workspace().unwrap();
    let mut gf16_out = vec![Elem::<Gf16>::ZERO; gf16_cert.length()];
    let gf16_res = gf16_dec
        .decode_soft_into(gf16_slab.as_view(), &mut gf16_out, &mut gf16_dec_ws)
        .unwrap();
    assert!(gf16_res.is_verified() && gf16_out == gf16_cw);

    // 3c. SC-LDPC sliding window.
    let b0 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 0), (0, 1, 0), (0, 2, 0)]).unwrap();
    let b1 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 1), (0, 1, 3)]).unwrap();
    let sc = SpatialCode::couple_binary(&[b0, b1], 12, 8, CouplingBoundary::Terminated).unwrap();
    let sc_cert = sc.certify().unwrap();
    let sc_enc = BinaryEncoder::new(&sc_cert).unwrap();
    let mut sc_enc_ws = sc_enc.workspace().unwrap();
    let sc_msg = deterministic_bits_u8(sc_cert.dimension(), 0x5343_574E_0001);
    let mut sc_cw = vec![0u8; sc_cert.length()];
    sc_enc
        .encode_bits_into(&sc_msg, &mut sc_cw, &mut sc_enc_ws)
        .unwrap();
    let sc_llrs = noisy_bpsk_llrs(&sc_cw, 0.50, 0x5343_574E_0002);
    let sc_plan = BinaryWindowPlan::new(&sc, 5).unwrap();
    let sc_dec = BinaryWindowDecoder::<f32>::new(
        &sc,
        &sc_plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        10,
    )
    .unwrap();
    let mut sc_dec_ws = sc_dec.workspace().unwrap();
    let mut sc_out = vec![0u8; sc_cert.length()];
    let sc_res = sc_dec
        .decode_bits_into(&sc_llrs, &mut sc_out, &mut sc_dec_ws)
        .unwrap();
    assert!(sc_res.is_verified() && sc_out == sc_cw);

    // 3d. GLDPC component MAP.
    let hamming = LocalCode::hamming(3).unwrap();
    let blocks = 8usize;
    let total_vars = blocks * 7;
    let mut offsets = Vec::with_capacity(blocks + 1);
    let mut vars = Vec::with_capacity(blocks * 7);
    offsets.push(0usize);
    for blk in 0..blocks {
        for j in 0..7 {
            vars.push(u32::try_from((blk * 7 + j * 3) % total_vars).unwrap());
        }
        offsets.push(vars.len());
    }
    let sg = TannerGraph::from_csr(u32::try_from(total_vars).unwrap(), &offsets, &vars).unwrap();
    let gldpc = GeneralizedCode::homogeneous(sg, hamming).unwrap();
    let g_cert = gldpc.certify().unwrap();
    let g_enc = BinaryEncoder::new(&g_cert).unwrap();
    let mut g_enc_ws = g_enc.workspace().unwrap();
    let g_msg = deterministic_bits_u8(g_cert.dimension(), 0x474C_4450_0001);
    let mut g_cw = vec![0u8; total_vars];
    g_enc
        .encode_bits_into(&g_msg, &mut g_cw, &mut g_enc_ws)
        .unwrap();
    let g_llrs = noisy_bpsk_llrs(&g_cw, 0.50, 0x474C_4450_0002);
    let g_dec = ComponentDecoder::<f32>::new(&gldpc, 1.0, Schedule::Layered, 8).unwrap();
    let mut g_dec_ws = g_dec.workspace().unwrap();
    let mut g_out = vec![0u8; total_vars];
    let g_res = g_dec
        .decode_bits_into(&g_llrs, &mut g_out, &mut g_dec_ws)
        .unwrap();
    assert!(g_res.is_verified() && g_out == g_cw);

    // 3e. Binary Wi-Fi & Mersenne31 erasure recovery + BinaryHarq.
    let info = wifi.default_information_set();
    let mut erased = sample_parity_erasures(WIFI_VARS, info, 162, 0x4552_4153_0002);
    let mut wifi_elems = vec![Elem::<Gf1>::ZERO; WIFI_VARS];
    bits_to_word_into(&frames.codeword, &mut wifi_elems).unwrap();
    let mut erased_in = wifi_elems.clone();
    for &c in &erased {
        erased_in[c] = Elem::<Gf1>::ZERO;
    }
    let bin_plan = BinaryRecoveryPlan::new(wifi.inner(), &erased).unwrap();
    let mut bin_ws = bin_plan.workspace().unwrap();
    let mut bin_rec = vec![Elem::<Gf1>::ZERO; WIFI_VARS];
    let bin_rep = bin_plan
        .recover_into(&erased_in, &mut bin_rec, &mut bin_ws)
        .unwrap();
    assert_eq!(bin_rep.erased_count, 162);
    assert_eq!(bin_rec, wifi_elems);
    erased.clear();

    let m31_deg = vec![3usize; 128];
    let m31_code: WeightedCode<Mersenne31> =
        peg_weighted::<Mersenne31>(64, &m31_deg, 0x4D31_4552).unwrap();
    let m31_cert = m31_code.certify().unwrap();
    let m31_enc = WeightedEncoder::new(&m31_cert).unwrap();
    let mut m31_enc_ws = m31_enc.workspace().unwrap();
    let m31_msg: Vec<Elem<Mersenne31>> = (0..m31_cert.dimension())
        .map(|i| Elem::<Mersenne31>::from_raw(u32::try_from(i).unwrap() * 13 + 5))
        .collect();
    let mut m31_cw = vec![Elem::<Mersenne31>::ZERO; 128];
    m31_enc
        .encode_into(&m31_msg, &mut m31_cw, &mut m31_enc_ws)
        .unwrap();
    let m31_info = m31_cert.default_information_set();
    let m31_erased = sample_parity_erasures(128, m31_info, 48, 0x4D31_4552_0002);
    let mut m31_rx = m31_cw.clone();
    for &c in &m31_erased {
        m31_rx[c] = Elem::<Mersenne31>::ZERO;
    }
    let m31_plan = WeightedRecoveryPlan::new(&m31_code, &m31_erased).unwrap();
    let mut m31_ws = m31_plan.workspace().unwrap();
    let mut m31_rec = vec![Elem::<Mersenne31>::ZERO; 128];
    let m31_rep = m31_plan
        .recover_into(&m31_rx, &mut m31_rec, &mut m31_ws)
        .unwrap();
    assert_eq!(m31_rep.erased_count, 48);
    assert_eq!(m31_rec, m31_cw);

    // 3f. Serial vs Rayon parallel 64-frame batch decode & HARQ combine.
    let mut batch_obs = Vec::with_capacity(64 * WIFI_VARS);
    let mut batch_expected = Vec::with_capacity(64 * WIFI_VARS);
    for f in 0..64usize {
        batch_obs.extend_from_slice(&frames.ldpc_i8_frames[f % 4]);
        batch_expected.extend_from_slice(&wifi_elems);
    }
    let mut batch_dec = BinaryDecoder::<i8>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        10,
    )
    .unwrap();
    batch_dec.set_early_termination(false);
    let mut batch_ws = BatchWorkspace::new(&batch_dec, 64).unwrap();
    let mut batch_out = vec![Elem::<Gf1>::ZERO; 64 * WIFI_VARS];
    let init_rep = BpReport {
        iterations: 0,
        satisfied_checks: 0,
        active_checks: 0,
        converged: false,
    };
    let mut batch_reps = [init_rep; 64];
    decode_batch_into(
        &batch_dec,
        &batch_obs,
        &mut batch_out,
        &mut batch_reps,
        &mut batch_ws,
    )
    .unwrap();
    assert_eq!(batch_out, batch_expected);
    batch_out.fill(Elem::<Gf1>::ZERO);
    decode_batch_par_into(
        &batch_dec,
        &batch_obs,
        &mut batch_out,
        &mut batch_reps,
        &mut batch_ws,
    )
    .unwrap();
    assert_eq!(batch_out, batch_expected);

    let shortened: Vec<u32> = (0..24u32).collect();
    let r1 = RateSchedule::circular(WIFI_VARS, 24, 480, &shortened).unwrap();
    let mut harq = BinaryHarq::<f32>::new(Shortening::new(WIFI_VARS, &shortened).unwrap()).unwrap();
    harq.combine(&r1, &vec![2.0f32; r1.tx_len()]).unwrap();
    assert_eq!(harq.rounds(), 1);

    VerificationReport {
        basis_vectors_verified: WIFI_INFO,
        oms_i8_iters: (oms_i8_ldpc, oms_i8_syn, oms_i8_aff),
        oms_f32_iters: (oms_f32_ldpc, oms_f32_syn, oms_f32_aff),
        spa_flood_iters: (spa_flood_ldpc, spa_flood_ltb, spa_flood_aff),
        spa_layer_iters: (spa_layer_ldpc, spa_layer_ltb, spa_layer_aff),
        labsticc_sp_report: labsticc_sp_res.into_report(),
        labsticc_ems_report: labsticc_ems_res.into_report(),
    }
}

#[cfg(test)]
mod tests {
    use super::verify_all;

    #[test]
    fn competitor_parity_gate_passes() {
        let rep = verify_all();
        eprintln!("{rep:#?}");
        assert_eq!(rep.basis_vectors_verified, 324);
        assert_eq!(rep.oms_i8_iters.0.len(), 4);
    }
}
