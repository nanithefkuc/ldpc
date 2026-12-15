//! End-to-end consumer ergonomics example for `ldpc`.
//!
//! Demonstrates Wi-Fi 802.11n encoding with shortening and HARQ combining,
//! sliding-window decoding of terminated spatially coupled LDPC codes, GLDPC
//! decoding via expanded binary BP (and exact MAP component BP when `std` is
//! enabled), and non-binary GF(16) BP + erasure recovery through a single
//! consumer-owned `SoftDecoder` adapter trait.
#![forbid(unsafe_code)]

use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem, FiniteField};
use fgraph::topology::TannerGraph;
use fgraph::weight::Weighted;
use ldpc::code::{WeightedCode, bits_to_word_into, word_to_bits_into};
#[cfg(feature = "std")]
use ldpc::component::{ComponentDecoder, ComponentWorkspace};
use ldpc::component::{GeneralizedCode, LocalCode};
use ldpc::construction::{CouplingBoundary, Protograph, SpatialCode, wifi_802_11n_rate_half};
use ldpc::decode::{BinaryDecoder, BinaryWorkspace, BpReport, Outcome, QaryDecoder, QaryWorkspace};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::error::Error;
use ldpc::rate::{BinaryHarq, RatePlan, transmit_bits_into};
use ldpc::recover::WeightedErasureDecoder;
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan, BinaryWindowWorkspace, WindowReport};
use linear_code::code::{Code, Dimension, Gf1, Membership, Syndrome};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::llr::Llr;
use softmetric::qary::{QarySlab, QaryView};

type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

trait SoftOutcome {
    fn is_verified(&self) -> bool;
    fn active_checks(&self) -> u32;
    fn satisfied_checks(&self) -> u32;
}

impl SoftOutcome for BpReport {
    fn is_verified(&self) -> bool {
        self.converged
    }

    fn active_checks(&self) -> u32 {
        self.active_checks
    }

    fn satisfied_checks(&self) -> u32 {
        self.satisfied_checks
    }
}

impl SoftOutcome for WindowReport {
    fn is_verified(&self) -> bool {
        self.converged
    }

    fn active_checks(&self) -> u32 {
        self.active_checks
    }

    fn satisfied_checks(&self) -> u32 {
        self.satisfied_checks
    }
}

trait SoftDecoder<'a, Obs, Sym> {
    type Workspace;
    type Report: SoftOutcome;

    fn allocate_workspace(&self) -> Result<Self::Workspace, Error>;

    fn decode_into(
        &self,
        observation: Obs,
        out: &mut [Sym],
        workspace: &mut Self::Workspace,
    ) -> Result<Outcome<Self::Report>, Error>;
}

impl<'a, L: Llr> SoftDecoder<'a, &'a [L], Elem<Gf1>> for BinaryDecoder<'_, L> {
    type Workspace = BinaryWorkspace<L>;
    type Report = BpReport;

    fn allocate_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace()
    }

    fn decode_into(
        &self,
        observation: &'a [L],
        out: &mut [Elem<Gf1>],
        workspace: &mut Self::Workspace,
    ) -> Result<Outcome<Self::Report>, Error> {
        self.decode_soft_into(observation, out, workspace)
    }
}

impl<'a, L: Llr> SoftDecoder<'a, &'a [L], Elem<Gf1>> for BinaryWindowDecoder<'_, '_, L> {
    type Workspace = BinaryWindowWorkspace<L>;
    type Report = WindowReport;

    fn allocate_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace()
    }

    fn decode_into(
        &self,
        observation: &'a [L],
        out: &mut [Elem<Gf1>],
        workspace: &mut Self::Workspace,
    ) -> Result<Outcome<Self::Report>, Error> {
        self.decode_soft_into(observation, out, workspace)
    }
}

impl<'a> SoftDecoder<'a, QaryView<'a, Gf16>, Elem<Gf16>> for QaryDecoder<'_, Gf16> {
    type Workspace = QaryWorkspace<Gf16>;
    type Report = BpReport;

    fn allocate_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace()
    }

    fn decode_into(
        &self,
        observation: QaryView<'a, Gf16>,
        out: &mut [Elem<Gf16>],
        workspace: &mut Self::Workspace,
    ) -> Result<Outcome<Self::Report>, Error> {
        self.decode_soft_into(observation, out, workspace)
    }
}

#[cfg(feature = "std")]
impl<'a, L: Llr> SoftDecoder<'a, &'a [L], Elem<Gf1>> for ComponentDecoder<'_, L> {
    type Workspace = ComponentWorkspace<L>;
    type Report = BpReport;

    fn allocate_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace()
    }

    fn decode_into(
        &self,
        observation: &'a [L],
        out: &mut [Elem<Gf1>],
        workspace: &mut Self::Workspace,
    ) -> Result<Outcome<Self::Report>, Error> {
        self.decode_soft_into(observation, out, workspace)
    }
}

fn decode_verified<'a, D, Obs, Sym>(
    decoder: &D,
    observation: Obs,
    out: &mut [Sym],
) -> Result<D::Report, Error>
where
    D: SoftDecoder<'a, Obs, Sym>,
{
    let mut workspace = decoder.allocate_workspace()?;
    let outcome = decoder.decode_into(observation, out, &mut workspace)?;
    assert!(outcome.is_verified(), "expected verified syndrome");
    let report = outcome.into_report();
    assert!(report.is_verified());
    assert_eq!(report.satisfied_checks(), report.active_checks());
    Ok(report)
}

fn run_wifi_harq() -> Result<(), Error> {
    let wifi = wifi_802_11n_rate_half();
    let info_set: Vec<usize> = (0..wifi.dimension()).collect();
    let enc = BinaryEncoder::systematic(&wifi, &info_set)?;
    let mut enc_ws = enc.workspace()?;

    // Zero the first 16 systematic information bits so those coordinates can
    // be shortened before transmission.
    let msg_bits: Vec<u8> = (0..wifi.dimension())
        .map(|i| {
            if i < 16 {
                0
            } else {
                u8::from((i * 5 + 1).is_multiple_of(3))
            }
        })
        .collect();
    let mut cw_bits = vec![0u8; wifi.length()];
    enc.encode_bits_into(&msg_bits, &mut cw_bits, &mut enc_ws)?;

    let mut cw_elems = vec![Elem::<Gf1>::ZERO; wifi.length()];
    bits_to_word_into(&cw_bits, &mut cw_elems)?;
    assert!(
        wifi.contains(&cw_elems, &mut ())
            .expect("membership check is infallible")
    );

    let shortened: Vec<u32> = (0..16).collect();
    let shortening = Shortening::new(wifi.length(), &shortened)?;
    let plan1 = RatePlan::new(
        RateSchedule::circular(wifi.length(), 16, 480, &shortened)?,
        Shortening::new(wifi.length(), &shortened)?,
    )?;
    let plan2 = RatePlan::new(
        RateSchedule::circular(wifi.length(), 496, 300, &shortened)?,
        Shortening::new(wifi.length(), &shortened)?,
    )?;

    let mut tx1 = vec![0u8; plan1.tx_len()];
    let mut tx2 = vec![0u8; plan2.tx_len()];
    transmit_bits_into(&plan1, &cw_bits, &mut tx1)?;
    transmit_bits_into(&plan2, &cw_bits, &mut tx2)?;

    let mut rx1: Vec<f32> = tx1
        .iter()
        .map(|&b| if b == 0 { 4.0 } else { -4.0 })
        .collect();
    for &idx in &[5usize, 65, 130, 210, 310, 420] {
        rx1[idx] = if tx1[idx] == 0 { -0.4 } else { 0.4 };
    }
    let rx2: Vec<f32> = tx2
        .iter()
        .map(|&b| if b == 0 { 4.0 } else { -4.0 })
        .collect();

    let mut harq = BinaryHarq::<f32>::new(shortening)?;
    harq.combine(plan1.schedule(), &rx1)?;
    harq.combine(plan2.schedule(), &rx2)?;
    assert_eq!(harq.rounds(), 2);

    let dec = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        20,
    )?;
    let mut decoded = vec![Elem::<Gf1>::ZERO; wifi.length()];
    let report = decode_verified(&dec, harq.channel(), &mut decoded)?;
    assert_eq!(decoded, cw_elems);

    let mut extracted = vec![Elem::<Gf1>::ZERO; wifi.dimension()];
    enc.extract_into(&decoded, &mut extracted);
    let mut recovered_bits = vec![0u8; wifi.dimension()];
    word_to_bits_into(&extracted, &mut recovered_bits);
    assert_eq!(recovered_bits, msg_bits);

    println!(
        "1. Wi-Fi 802.11n HARQ: n={}, k={}, rounds={}, satisfied={}/{}",
        wifi.length(),
        wifi.dimension(),
        harq.rounds(),
        report.satisfied_checks(),
        report.active_checks(),
    );
    Ok(())
}

fn run_spatial_window() -> Result<(), Error> {
    let b0 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 0), (0, 1, 0), (0, 2, 0)])?;
    let b1 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 1), (0, 1, 3)])?;
    let sc = SpatialCode::couple_binary(&[b0, b1], 6, 4, CouplingBoundary::Terminated)?;
    let cert = sc.certify()?;
    assert_eq!(cert.length(), 72);
    assert_eq!(cert.rank(), 28);
    assert_eq!(cert.dimension(), 44);

    let enc = BinaryEncoder::new(&cert)?;
    let mut enc_ws = enc.workspace()?;
    let msg: Vec<Elem<Gf1>> = (0..cert.dimension())
        .map(|i| {
            if i.is_multiple_of(5) {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect();
    let mut cw = vec![Elem::<Gf1>::ZERO; cert.length()];
    enc.encode_into(&msg, &mut cw, &mut enc_ws)?;

    let mut syn = vec![Elem::<Gf1>::ONE; sc.inner().logical_check_count()];
    cert.syndrome_into(&cw, &mut syn, &mut ())
        .expect("syndrome check is infallible");
    assert!(syn.iter().all(|e| e.is_zero()));

    let mut obs: Vec<f32> = cw
        .iter()
        .map(|&e| if e.is_zero() { 4.5 } else { -4.5 })
        .collect();
    for &flip in &[24usize, 52] {
        obs[flip] = if cw[flip].is_zero() { -0.25 } else { 0.25 };
    }

    let plan = BinaryWindowPlan::new(&sc, 2)?;
    let dec = BinaryWindowDecoder::<f32>::new(
        &sc,
        &plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        10,
    )?;
    let mut decoded = vec![Elem::<Gf1>::ZERO; cert.length()];
    let report = decode_verified(&dec, obs.as_slice(), &mut decoded)?;
    assert_eq!(decoded, cw);

    println!(
        "2. SC-LDPC window: sections={}, n={}, satisfied={}/{}",
        sc.coupling_length(),
        sc.length(),
        report.satisfied_checks(),
        report.active_checks(),
    );
    Ok(())
}

fn run_gldpc() -> Result<(), Error> {
    let hamming = LocalCode::hamming(3)?;
    let graph = TannerGraph::from_csr(
        13,
        &[0, 7, 14],
        &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
    )?;
    let gldpc = GeneralizedCode::homogeneous(graph, hamming)?;
    let cert = gldpc.certify()?;
    assert_eq!(cert.length(), 13);
    assert_eq!(cert.rank(), 6);
    assert_eq!(cert.dimension(), 7);

    let enc = BinaryEncoder::new(&cert)?;
    let mut enc_ws = enc.workspace()?;
    let msg: Vec<Elem<Gf1>> = (0..cert.dimension())
        .map(|i| {
            if i.is_multiple_of(2) {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect();
    let mut cw = vec![Elem::<Gf1>::ZERO; cert.length()];
    enc.encode_into(&msg, &mut cw, &mut enc_ws)?;
    assert!(
        cert.contains(&cw, &mut ())
            .expect("membership check is infallible")
    );

    let mut obs: Vec<f32> = cw
        .iter()
        .map(|&e| if e.is_zero() { 5.0 } else { -5.0 })
        .collect();
    obs[9] = if cw[9].is_zero() { -0.3 } else { 0.3 };

    let exp_dec =
        gldpc.expanded_decoder::<f32>(SingleParity::sum_product(), Schedule::Layered, 12)?;
    let mut exp_out = vec![Elem::<Gf1>::ZERO; cert.length()];
    let exp_report = decode_verified(&exp_dec, obs.as_slice(), &mut exp_out)?;
    assert_eq!(exp_out, cw);

    #[cfg(feature = "std")]
    {
        let comp_dec = gldpc.component_decoder::<f32>(1.0, Schedule::Flooding, 4)?;
        let mut comp_out = vec![Elem::<Gf1>::ZERO; cert.length()];
        let comp_report = decode_verified(&comp_dec, obs.as_slice(), &mut comp_out)?;
        assert_eq!(comp_out, cw);
        assert_eq!(comp_report.active_checks(), 2);
    }

    println!(
        "3. GLDPC Hamming(3): n={}, k={}, expanded_satisfied={}/{}",
        cert.length(),
        cert.dimension(),
        exp_report.satisfied_checks(),
        exp_report.active_checks(),
    );
    Ok(())
}

fn run_qary_and_erasure() -> Result<(), Error> {
    let w1 = Weighted::new(Elem::<Gf16>::ONE).expect("field ONE is non-zero");
    let wa = Weighted::new(Elem::<Gf16>::from_index(2).expect("2 < 16")).expect("2 is non-zero");
    let wa2 = Weighted::new(Elem::<Gf16>::from_index(4).expect("4 < 16")).expect("4 is non-zero");
    let wcode = WeightedCode::<Gf16>::from_csr(
        6,
        &[0, 3, 6, 9],
        &[0, 1, 3, 1, 2, 4, 0, 2, 5],
        &[w1, wa, w1, w1, wa2, w1, wa, w1, w1],
    )?;
    let cert = wcode.certify()?;
    let enc = WeightedEncoder::systematic(&cert, &[0, 1, 2])?;
    let mut enc_ws = enc.workspace()?;

    let msg = [
        Elem::<Gf16>::from_index(3).expect("3 < 16"),
        Elem::<Gf16>::from_index(7).expect("7 < 16"),
        Elem::<Gf16>::from_index(11).expect("11 < 16"),
    ];
    let mut cw = vec![Elem::<Gf16>::ZERO; cert.length()];
    enc.encode_into(&msg, &mut cw, &mut enc_ws)?;
    assert!(
        cert.contains(&cw, &mut ())
            .expect("membership check is infallible")
    );

    let order = 16usize;
    let mut raw = vec![-8.0f32; cert.length() * order];
    for (coord, &sym) in cw.iter().enumerate() {
        let row = &mut raw[coord * order..(coord + 1) * order];
        let idx = usize::try_from(sym.to_index()).expect("GF(16) index fits usize");
        if coord == 1 {
            row[idx] = -0.3;
            row[idx ^ 1] = 0.0;
        } else {
            row[idx] = 0.0;
        }
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw)?;
    let dec = QaryDecoder::<Gf16>::new(&wcode, Algorithm::SumProduct, Schedule::Layered, 10)?;
    let mut decoded = vec![Elem::<Gf16>::ZERO; cert.length()];
    let report = decode_verified(&dec, slab.as_view(), &mut decoded)?;
    assert_eq!(decoded, cw);

    let edec = WeightedErasureDecoder::new(&wcode);
    let mut ews = edec.workspace()?;
    let mut received = cw.clone();
    received[0] = Elem::<Gf16>::ZERO;
    received[1] = Elem::<Gf16>::ZERO;
    received[4] = Elem::<Gf16>::ZERO;
    let mut recovered = vec![Elem::<Gf16>::ZERO; cert.length()];
    let ereport = edec.recover_into(&received, &[0, 1, 4], &mut recovered, &mut ews)?;
    assert_eq!(ereport.erased_count, 3);
    assert_eq!(ereport.peeled_count, 3);
    assert_eq!(ereport.residual_unknowns, 0);
    assert_eq!(recovered, cw);

    println!(
        "4. Non-binary GF(16): n={}, k={}, bp_satisfied={}/{}, peeled={}",
        cert.length(),
        cert.dimension(),
        report.satisfied_checks(),
        report.active_checks(),
        ereport.peeled_count,
    );
    Ok(())
}

fn main() -> Result<(), Error> {
    run_wifi_harq()?;
    run_spatial_window()?;
    run_gldpc()?;
    run_qary_and_erasure()?;
    Ok(())
}
