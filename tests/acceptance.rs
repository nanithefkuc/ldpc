//! Comprehensive adversarial acceptance suite exercised exclusively through
//! public `ldpc` and ecosystem APIs across feature configurations.

use core::error::Error as CoreError;

use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use bp_engine::{DecodeError, Schedule};
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FieldElem, FiniteField};
use fgraph::GraphError;
use fgraph::topology::TannerGraph;
use fgraph::weight::Weighted;
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use ldpc::code::{BinaryCode, WeightedCode, bits_to_word_into, word_to_bits_into};
#[cfg(feature = "std")]
use ldpc::component::MAX_COMPONENT_RANK;
use ldpc::component::{GeneralizedCode, LocalCode};
use ldpc::construction::{
    CouplingBoundary, Protograph, SpatialCode, peg_binary, peg_weighted, wifi_802_11n_rate_half,
    wifi_802_11n_rate_half_protograph,
};
#[cfg(feature = "parallel")]
use ldpc::decode::decode_batch_par_into;
use ldpc::decode::{BatchWorkspace, BinaryDecoder, BpReport, QaryDecoder, decode_batch_into};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::error::Error;
use ldpc::rate::{
    BinaryHarq, MAX_EVIDENCE_OBS, QaryHarq, RatePlan, dematch_binary_into, dematch_qary_into,
    transmit_binary_into, transmit_bits_into, transmit_weighted_into,
};
use ldpc::recover::{
    BinaryErasureDecoder, BinaryRecoveryPlan, RecoveryReport, WeightedErasureDecoder,
    WeightedRecoveryPlan,
};
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan, QaryWindowDecoder, QaryWindowPlan};
use linear_code::code::{Code, Dimension, Gf1, Membership, Syndrome};
use linear_code::error::CodeError;
use ratematch::RateMatchError;
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::MetricError;
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::Seed;

type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
type Gf32Tower = FiniteField<2, 32, fgf::extension::Extension<fgf::binary::Rijndael32, 2>>;

fn m31(val: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(val)
}

#[test]
fn normative_wifi_802_11n_and_singular_regression_matrices() {
    // 1. Normative IEEE 802.11n (648, 324) code.
    let cert = wifi_802_11n_rate_half();
    let lifted_cert = wifi_802_11n_rate_half_protograph()
        .lift_binary(27)
        .unwrap()
        .certify()
        .unwrap();
    assert_eq!(cert, lifted_cert);
    assert_eq!(cert.length(), 648);
    assert_eq!(cert.rank(), 324);
    assert_eq!(cert.dimension(), 324);

    let enc_default = BinaryEncoder::new(&cert).unwrap();
    let sys_info: Vec<usize> = (0..324).collect();
    let enc_sys = BinaryEncoder::systematic(&cert, &sys_info).unwrap();

    let msg_bits: Vec<u8> = (0usize..324)
        .map(|i| u8::from((i * 11 + 3).is_multiple_of(7)))
        .collect();
    let mut msg_elems = vec![Elem::<Gf1>::ZERO; 324];
    bits_to_word_into(&msg_bits, &mut msg_elems).unwrap();

    let mut ws_def = enc_default.workspace().unwrap();
    let mut ws_sys = enc_sys.workspace().unwrap();
    let mut cw_def = vec![Elem::<Gf1>::ZERO; 648];
    let mut cw_sys = vec![Elem::<Gf1>::ZERO; 648];
    enc_default
        .encode_into(&msg_elems, &mut cw_def, &mut ws_def)
        .unwrap();
    enc_sys
        .encode_into(&msg_elems, &mut cw_sys, &mut ws_sys)
        .unwrap();

    let mut cw_sys_bits = vec![0u8; 648];
    word_to_bits_into(&cw_sys, &mut cw_sys_bits);
    assert_eq!(&cw_sys_bits[..324], msg_bits.as_slice());

    cert.membership_workspace().unwrap();
    assert!(cert.contains(&cw_def, &mut ()).unwrap());
    assert!(cert.contains(&cw_sys, &mut ()).unwrap());

    let mut syn = vec![Elem::<Gf1>::ONE; 324];
    cert.syndrome_workspace().unwrap();
    cert.syndrome_into(&cw_sys, &mut syn, &mut ()).unwrap();
    assert_eq!(syn, vec![Elem::<Gf1>::ZERO; 324]);

    let dec = BinaryDecoder::<f32>::new(
        cert.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        20,
    )
    .unwrap();
    let mut dec_ws = dec.workspace().unwrap();
    let mut ch = BiAwgn::new(Seed::new(0x5749_4649_4143_4331).stream(0), 0.70).unwrap();
    let rx_samples = ch.apply(Bits::unpacked(&cw_sys_bits)).unwrap();
    let mut obs = vec![0.0f32; 648];
    awgn_llr_into(&rx_samples, ch.variance(), &mut obs);
    let init_errors = obs
        .iter()
        .zip(&cw_sys_bits)
        .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
        .count();
    assert!(init_errors > 0, "BI-AWGN test must require BP decoding");
    let mut decoded_bits = vec![9u8; 648];
    let outcome = dec
        .decode_bits_into(&obs, &mut decoded_bits, &mut dec_ws)
        .unwrap();
    assert!(outcome.is_verified());
    assert_eq!(decoded_bits, cw_sys_bits);

    // Batch decode + parallel parity + transactional failure rollback.
    let mut batch_ws = BatchWorkspace::new(&dec, 2).unwrap();
    let mut batch_obs = Vec::with_capacity(2 * 648);
    batch_obs.extend_from_slice(&obs);
    batch_obs.extend(
        cw_def
            .iter()
            .map(|e| if e.is_zero() { 4.0f32 } else { -4.0f32 }),
    );
    let mut batch_out = vec![Elem::<Gf1>::ZERO; 2 * 648];
    let init_r = BpReport {
        iterations: 0,
        satisfied_checks: 0,
        active_checks: 0,
        converged: false,
    };
    let mut batch_reports = [init_r; 2];
    decode_batch_into(
        &dec,
        &batch_obs,
        &mut batch_out,
        &mut batch_reports,
        &mut batch_ws,
    )
    .unwrap();
    assert!(batch_reports.iter().all(|r| r.converged));
    assert_eq!(&batch_out[..648], cw_sys.as_slice());
    assert_eq!(&batch_out[648..], cw_def.as_slice());

    #[cfg(feature = "parallel")]
    {
        let mut par_ws = BatchWorkspace::new(&dec, 2).unwrap();
        let mut par_out = vec![Elem::<Gf1>::ZERO; 2 * 648];
        let mut par_reports = [init_r; 2];
        decode_batch_par_into(
            &dec,
            &batch_obs,
            &mut par_out,
            &mut par_reports,
            &mut par_ws,
        )
        .unwrap();
        assert_eq!(par_out, batch_out);
        assert_eq!(par_reports, batch_reports);
    }

    // 2. Regression: 12x24 Z=27 shift matrix with (0,12)=1, (6,12)=0, (9,12)=17
    // whose trailing parity submatrix H[:, 324..648] has rank 322 while full H has rank 324.
    #[rustfmt::skip]
    let singular_parity_shifts: [i32; 12 * 24] = [
        0, -1, -1, -1,  0,  0, -1, -1,  0, -1, -1,  0,  1,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       22,  0, -1, -1, 17, -1,  0,  0, 12, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        6, -1,  0, -1, 10, -1, -1, -1, 24, -1,  0, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1,
        2, -1, -1,  0, 20, -1, -1, -1, 25,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1,
       23, -1, -1, -1,  3, -1, -1, -1,  0, -1,  9, 11, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1,
       24, -1, 23,  1, 17, -1,  3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1,
       25, -1, -1, -1,  8, -1, -1, -1,  7, 18, -1, -1,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1,
       13, 24, -1, -1,  0, -1,  8, -1,  6, -1, -1, -1, -1,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1,
        7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1,
       11, -1, -1, -1, 19, -1, -1, -1, 13, -1, -1,  3, 17, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1,
       25, -1,  8, -1, 23, 18, -1, 14,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0,
        3, -1, -1, -1, 16, -1, -1,  2, 25,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,
    ];
    let reg_proto = Protograph::<()>::from_shift_matrix(12, 24, &singular_parity_shifts).unwrap();
    let reg_code = reg_proto.lift_binary(27).unwrap();
    let reg_cert = reg_code.certify().unwrap();
    assert_eq!(reg_cert.rank(), 324);
    assert_eq!(reg_cert.dimension(), 324);
    assert_eq!(
        BinaryEncoder::systematic(&reg_cert, &sys_info).unwrap_err(),
        Error::Matrix(CodeError::NotInformationSet)
    );
    let reg_enc = BinaryEncoder::new(&reg_cert).unwrap();
    let mut reg_ws = reg_enc.workspace().unwrap();
    let mut reg_cw = vec![Elem::<Gf1>::ZERO; 648];
    reg_enc
        .encode_into(&msg_elems, &mut reg_cw, &mut reg_ws)
        .unwrap();
    assert!(reg_cert.contains(&reg_cw, &mut ()).unwrap());
    let mut reg_extracted = vec![Elem::<Gf1>::ZERO; 324];
    reg_enc.extract_into(&reg_cw, &mut reg_extracted);
    assert_eq!(reg_extracted, msg_elems);

    // 3. Genuine rank-deficient Z=27 lifted code (C(1 + x + x^17) | C(1 + x + x^17)):
    // rank == 25 < 27, dimension == 29, singular 29-element info subset rejected.
    let rank_def_proto = Protograph::<()>::from_entries(
        1,
        2,
        &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 0, 17),
            (0, 1, 0),
            (0, 1, 1),
            (0, 1, 17),
        ],
    )
    .unwrap();
    let rank_def_cert = rank_def_proto.lift_binary(27).unwrap().certify().unwrap();
    assert_eq!(rank_def_cert.rank(), 25);
    assert_eq!(rank_def_cert.dimension(), 29);
    // Omitting both col 0 and col 27 puts two identical columns into the 25-column parity set.
    let bad_info_29: Vec<usize> = (1..27).chain(28..31).collect();
    assert_eq!(bad_info_29.len(), 29);
    assert_eq!(
        BinaryEncoder::systematic(&rank_def_cert, &bad_info_29).unwrap_err(),
        Error::Matrix(CodeError::NotInformationSet)
    );
    let ok_def_enc = BinaryEncoder::new(&rank_def_cert).unwrap();
    let mut ok_def_ws = ok_def_enc.workspace().unwrap();
    let ok_def_msg = vec![Elem::<Gf1>::ONE; 29];
    let mut ok_def_cw = vec![Elem::<Gf1>::ZERO; 54];
    ok_def_enc
        .encode_into(&ok_def_msg, &mut ok_def_cw, &mut ok_def_ws)
        .unwrap();
    assert!(rank_def_cert.contains(&ok_def_cw, &mut ()).unwrap());
}

#[test]
fn logical_zero_rows_and_empty_trivial_endpoints() {
    // BinaryCode::from_logical_csr preserving zero rows at start, middle, and end.
    let b_logical = BinaryCode::from_logical_csr(
        5,
        &[0, 0, 3, 3, 6, 6],
        &[
            0, 1, 2, //
            2, 3, 4, //
        ],
    )
    .unwrap();
    assert_eq!(b_logical.logical_check_count(), 5);
    assert_eq!(b_logical.active_check_count(), 2);
    assert_eq!(b_logical.active_to_logical(), Some(&[1u32, 3][..]));
    assert_eq!(b_logical.logical_check_of(0), Some(1));
    assert_eq!(b_logical.logical_check_of(1), Some(3));
    assert_eq!(b_logical.logical_check_of(2), None);

    let mut b_syn = [Elem::<Gf1>::ONE; 5];
    let b_word = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
    ];
    b_logical
        .syndrome_into(&b_word, &mut b_syn, &mut ())
        .unwrap();
    assert_eq!(b_syn, [Elem::<Gf1>::ZERO; 5]);
    let mut b_syn_bits = [9u8; 5];
    b_logical
        .syndrome_hard_into(&[1, 0, 0, 0, 0], &mut b_syn_bits)
        .unwrap();
    assert_eq!(b_syn_bits, [0, 1, 0, 0, 0]);

    let b_dec = BinaryDecoder::<f32>::new(
        &b_logical,
        SingleParity::sum_product(),
        Schedule::Layered,
        8,
    )
    .unwrap();
    let mut b_ws = b_dec.workspace().unwrap();
    let mut b_out = [0u8; 5];
    let b_res = b_dec
        .decode_bits_into(&[-4.0, -4.0, 4.0, -4.0, -4.0], &mut b_out, &mut b_ws)
        .unwrap();
    assert!(b_res.is_verified());
    assert_eq!(b_res.report().active_checks, 2);

    // WeightedCode::from_logical_csr over Mersenne31 & GF(256).
    let wm1 = Weighted::new(m31(3)).unwrap();
    let wm2 = Weighted::new(m31(5)).unwrap();
    let w_logical = WeightedCode::<Mersenne31>::from_logical_csr(
        4,
        &[0, 0, 2, 2, 4],
        &[0, 1, 2, 3],
        &[wm1, wm2, wm1, wm2],
    )
    .unwrap();
    assert_eq!(w_logical.logical_check_count(), 4);
    assert_eq!(w_logical.active_check_count(), 2);
    assert_eq!(w_logical.active_to_logical(), Some(&[1u32, 3][..]));
    let mut w_syn = [m31(7); 4];
    w_logical
        .syndrome_into(&[m31(1), m31(0), m31(0), m31(1)], &mut w_syn, &mut ())
        .unwrap();
    assert_eq!(w_syn, [m31(0), m31(3), m31(0), m31(5)]);

    let wg1 = Weighted::new(Elem::<Gf256>::ONE).unwrap();
    let wg2 = Weighted::new(Elem::<Gf256>::from_raw(0x13)).unwrap();
    let q_logical =
        WeightedCode::<Gf256>::from_logical_csr(3, &[0, 0, 2, 2], &[0, 1], &[wg1, wg2]).unwrap();
    assert_eq!(q_logical.active_to_logical(), Some(&[1u32][..]));
    let q_dec = QaryDecoder::<Gf256>::new(&q_logical, Algorithm::SumProduct, Schedule::Flooding, 4)
        .unwrap();
    let mut q_ws = q_dec.workspace().unwrap();
    let q_slab = QarySlab::<Gf256>::uniform(3).unwrap();
    let mut q_out = [Elem::<Gf256>::ZERO; 3];
    let q_res = q_dec
        .decode_soft_into(q_slab.as_view(), &mut q_out, &mut q_ws)
        .unwrap();
    assert!(q_res.is_verified());
    assert_eq!(q_res.report().active_checks, 1);

    // Trivial endpoints: n = 0, k = 0, k = n across encode, decode, recover, rate.
    let bin_n0 = BinaryCode::from_csr(0, &[0], &[])
        .unwrap()
        .certify()
        .unwrap();
    let bin_k0 = BinaryCode::from_csr(3, &[0, 1, 2, 3], &[0, 1, 2])
        .unwrap()
        .certify()
        .unwrap();
    let bin_kn = BinaryCode::from_csr(3, &[0], &[])
        .unwrap()
        .certify()
        .unwrap();
    assert_eq!(bin_n0.dimension(), 0);
    assert_eq!(bin_k0.dimension(), 0);
    assert_eq!(bin_kn.dimension(), 3);

    for (cert, msg) in [
        (&bin_n0, &[][..]),
        (&bin_k0, &[][..]),
        (
            &bin_kn,
            &[Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE][..],
        ),
    ] {
        let enc = BinaryEncoder::new(cert).unwrap();
        let mut ews = enc.workspace().unwrap();
        let mut cw = vec![Elem::<Gf1>::ZERO; cert.length()];
        enc.encode_into(msg, &mut cw, &mut ews).unwrap();
        assert!(cert.contains(&cw, &mut ()).unwrap());

        let dec =
            BinaryDecoder::<f32>::new(cert.inner(), SingleParity::min_sum(), Schedule::Flooding, 2)
                .unwrap();
        let mut dws = dec.workspace().unwrap();
        let obs: Vec<f32> = cw
            .iter()
            .map(|e| if e.is_zero() { 3.0 } else { -3.0 })
            .collect();
        let mut out = vec![Elem::<Gf1>::ZERO; cert.length()];
        assert!(
            dec.decode_soft_into(&obs, &mut out, &mut dws)
                .unwrap()
                .is_verified()
        );
        assert_eq!(out, cw);

        let edec = BinaryErasureDecoder::new(cert.inner());
        let mut rws = edec.workspace().unwrap();
        let mut rec = vec![Elem::<Gf1>::ZERO; cert.length()];
        edec.recover_into(&cw, &[], &mut rec, &mut rws).unwrap();
        assert_eq!(rec, cw);

        let rplan = BinaryRecoveryPlan::new(cert.inner(), &[]).unwrap();
        let mut rpws = rplan.workspace().unwrap();
        rplan.recover_into(&cw, &mut rec, &mut rpws).unwrap();
        assert_eq!(rec, cw);

        let rp = RatePlan::unshortened(RateSchedule::identity(cert.length()).unwrap()).unwrap();
        let mut tx = vec![Elem::<Gf1>::ZERO; cert.length()];
        transmit_binary_into(&rp, &cw, &mut tx).unwrap();
        let mut dm = vec![0.0f32; cert.length()];
        dematch_binary_into(&rp, &obs, &mut dm).unwrap();
        let mut harq =
            BinaryHarq::<f32>::new(Shortening::new(cert.length(), &[]).unwrap()).unwrap();
        harq.combine(rp.schedule(), &obs).unwrap();
        assert_eq!(harq.channel(), dm.as_slice());
    }

    let w_n0 = WeightedCode::<Gf4>::from_csr(0, &[0], &[], &[])
        .unwrap()
        .certify()
        .unwrap();
    let w_k0 = WeightedCode::<Gf4>::from_csr(
        2,
        &[0, 1, 2],
        &[0, 1],
        &[
            Weighted::new(Elem::<Gf4>::ONE).unwrap(),
            Weighted::new(Elem::<Gf4>::ONE).unwrap(),
        ],
    )
    .unwrap()
    .certify()
    .unwrap();
    let w_kn = WeightedCode::<Gf4>::from_csr(2, &[0], &[], &[])
        .unwrap()
        .certify()
        .unwrap();
    let s1 = Elem::<Gf4>::from_index(1).unwrap();
    let s2 = Elem::<Gf4>::from_index(2).unwrap();
    for (cert, msg) in [(&w_n0, &[][..]), (&w_k0, &[][..]), (&w_kn, &[s1, s2][..])] {
        let enc = WeightedEncoder::new(cert).unwrap();
        let mut ews = enc.workspace().unwrap();
        let mut cw = vec![Elem::<Gf4>::ZERO; cert.length()];
        enc.encode_into(msg, &mut cw, &mut ews).unwrap();
        assert!(cert.contains(&cw, &mut ()).unwrap());

        let dec =
            QaryDecoder::<Gf4>::new(cert.inner(), Algorithm::SumProduct, Schedule::Flooding, 2)
                .unwrap();
        let mut dws = dec.workspace().unwrap();
        let slab = QarySlab::<Gf4>::certain(&cw).unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; cert.length()];
        assert!(
            dec.decode_soft_into(slab.as_view(), &mut out, &mut dws)
                .unwrap()
                .is_verified()
        );
        assert_eq!(out, cw);

        let rplan = WeightedRecoveryPlan::new(cert.inner(), &[]).unwrap();
        let mut rpws = rplan.workspace().unwrap();
        rplan.recover_into(&cw, &mut out, &mut rpws).unwrap();
        assert_eq!(out, cw);

        let rp = RatePlan::unshortened(RateSchedule::identity(cert.length()).unwrap()).unwrap();
        let mut tx = vec![Elem::<Gf4>::ZERO; cert.length()];
        transmit_weighted_into(&rp, &cw, &mut tx).unwrap();
        let mut dm = vec![0.0f32; cert.length() * 4];
        dematch_qary_into(&rp, slab.as_view(), &mut dm).unwrap();
        let mut qh = QaryHarq::<Gf4>::new(Shortening::new(cert.length(), &[]).unwrap()).unwrap();
        qh.combine(rp.schedule(), slab.as_view()).unwrap();
        assert_eq!(qh.channel().as_slice(), dm.as_slice());
    }
}

#[test]
fn protograph_cancellations_tail_biting_and_m31_subtraction_oracle() {
    // Binary cancellation in QC protograph.
    let p_bin = Protograph::<()>::from_entries(2, 2, &[(0, 0, 1), (0, 0, 1), (1, 1, 2)]).unwrap();
    let c_bin = p_bin.lift_binary(3).unwrap();
    assert_eq!(c_bin.logical_check_count(), 6);
    assert_eq!(c_bin.active_check_count(), 3);
    assert_eq!(c_bin.active_to_logical(), Some(&[3u32, 4, 5][..]));

    // GF(256) char-2 cancellation & combination.
    let w1 = Weighted::new(Elem::<Gf256>::from_raw(0x13)).unwrap();
    let w2 = Weighted::new(Elem::<Gf256>::from_raw(0x27)).unwrap();
    let p256 = Protograph::<Weighted<Gf256>>::from_weighted_entries(
        2,
        2,
        &[(0, 0, 0, w1), (0, 0, 0, w1), (1, 0, 1, w1), (1, 0, 1, w2)],
    )
    .unwrap();
    let c256 = p256.lift_weighted(2).unwrap();
    assert_eq!(c256.active_check_count(), 2);
    assert_eq!(
        c256.graph().check_weights(0).unwrap()[0].get(),
        w1.get().add(w2.get())
    );

    // Odd-characteristic Mersenne31 tail-biting with length <= memory (L = 2 <= mu = 2).
    let a = m31(5);
    let neg_a = a.neg();
    let b = m31(7);
    let mb0 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
        1,
        2,
        &[(0, 0, 1, Weighted::new(a).unwrap())],
    )
    .unwrap();
    let mb1 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
        1,
        2,
        &[(0, 1, 0, Weighted::new(b).unwrap())],
    )
    .unwrap();
    let mb2 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
        1,
        2,
        &[(0, 0, 1, Weighted::new(neg_a).unwrap())],
    )
    .unwrap();
    let mtb =
        SpatialCode::couple_weighted(&[mb0, mb1, mb2], 2, 2, CouplingBoundary::TailBiting).unwrap();
    let mut exp_tb = Matrix::<Mersenne31>::zeros(4, 8).unwrap();
    exp_tb.set(0, 6, b);
    exp_tb.set(1, 7, b);
    exp_tb.set(2, 2, b);
    exp_tb.set(3, 3, b);
    assert_eq!(mtb.inner().to_dense().unwrap(), exp_tb);

    // Odd-characteristic Mersenne31 subtraction oracle (distinguishing -a from XOR).
    // Parity check: 1*x0 + 1*x1 + 1*x2 = 0 => for x0 = 5, x1 = 7, x2 = -12 (NOT 5 ^ 7 = 2!).
    let mut h_odd = Matrix::<Mersenne31>::zeros(1, 3).unwrap();
    h_odd.set(0, 0, Elem::<Mersenne31>::ONE);
    h_odd.set(0, 1, Elem::<Mersenne31>::ONE);
    h_odd.set(0, 2, Elem::<Mersenne31>::ONE);
    let odd_code = WeightedCode::from_parity_check(&h_odd).unwrap();
    let odd_cert = odd_code.certify().unwrap();
    let odd_enc = WeightedEncoder::systematic(&odd_cert, &[0, 1]).unwrap();
    let mut odd_ws = odd_enc.workspace().unwrap();
    let mut cw = [m31(0); 3];
    odd_enc
        .encode_into(&[m31(5), m31(7)], &mut cw, &mut odd_ws)
        .unwrap();
    assert_eq!(cw, [m31(5), m31(7), m31(12).neg()]);
    assert_ne!(cw[2], m31(2));

    let edec = WeightedErasureDecoder::new(&odd_code);
    let mut ews = edec.workspace().unwrap();
    let mut rec = [m31(0); 3];
    edec.recover_into(&[m31(5), m31(7), m31(0)], &[2], &mut rec, &mut ews)
        .unwrap();
    assert_eq!(rec, cw);

    let rplan = WeightedRecoveryPlan::new(&odd_code, &[2]).unwrap();
    let mut rws = rplan.workspace().unwrap();
    rplan
        .recover_into(&[m31(5), m31(7), m31(0)], &mut rec, &mut rws)
        .unwrap();
    assert_eq!(rec, cw);
}

#[test]
fn erasure_inconsistency_before_underdetermination_and_replay() {
    // Binary: rank-deficient residual system (2 rows over [0,1] + isolated [3]) that is ALSO inconsistent.
    let mut h_b = BitMatrix::zeros(2, 4).unwrap();
    h_b.set(0, 0, true);
    h_b.set(0, 1, true);
    h_b.set(0, 2, true);
    h_b.set(1, 0, true);
    h_b.set(1, 1, true);
    let b_code = BinaryCode::from_parity_check(&h_b).unwrap();
    let b_dec = BinaryErasureDecoder::new(&b_code);
    let mut b_ws = b_dec.workspace().unwrap();
    let sentinel_b = [Elem::<Gf1>::ONE; 4];
    let mut b_out = sentinel_b;
    // x2 = 1 forces x0 + x1 = 1 and x0 + x1 = 0 simultaneously while x3 is isolated.
    assert_eq!(
        b_dec.recover_into(
            &[
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
            ],
            &[3, 0, 1],
            &mut b_out,
            &mut b_ws,
        ),
        Err(Error::InconsistentObservations)
    );
    assert_eq!(b_out, sentinel_b);

    // Consistent rank-deficient pattern returns Underdetermined without mutating `out`.
    assert_eq!(
        b_dec.recover_into(&[Elem::<Gf1>::ZERO; 4], &[3, 0, 1], &mut b_out, &mut b_ws,),
        Err(Error::Underdetermined {
            unknowns: 3,
            rank: 1,
        })
    );
    assert_eq!(b_out, sentinel_b);

    // Weighted Mersenne31: inconsistency before underdetermination + consistent Underdetermined.
    let mut h_m = Matrix::<Mersenne31>::zeros(2, 4).unwrap();
    h_m.set(0, 0, m31(1));
    h_m.set(0, 1, m31(2));
    h_m.set(0, 2, m31(1));
    h_m.set(1, 0, m31(3));
    h_m.set(1, 1, m31(6));
    let m_code = WeightedCode::from_parity_check(&h_m).unwrap();
    let m_dec = WeightedErasureDecoder::new(&m_code);
    let mut m_ws = m_dec.workspace().unwrap();
    let sentinel_m = [m31(99); 4];
    let mut m_out = sentinel_m;
    assert_eq!(
        m_dec.recover_into(
            &[m31(0), m31(0), m31(1), m31(0)],
            &[3, 1, 0],
            &mut m_out,
            &mut m_ws,
        ),
        Err(Error::InconsistentObservations)
    );
    assert_eq!(m_out, sentinel_m);
    assert_eq!(
        m_dec.recover_into(&[m31(0); 4], &[3, 1, 0], &mut m_out, &mut m_ws),
        Err(Error::Underdetermined {
            unknowns: 3,
            rank: 1,
        })
    );
    assert_eq!(m_out, sentinel_m);

    // BinaryRecoveryPlan transactional error preservation + replay on same workspace.
    let mut h_plan = BitMatrix::zeros(4, 5).unwrap();
    h_plan.set(0, 0, true);
    h_plan.set(0, 1, true);
    h_plan.set(0, 2, true);
    h_plan.set(1, 0, true);
    h_plan.set(1, 3, true);
    h_plan.set(2, 2, true);
    h_plan.set(2, 3, true);
    h_plan.set(2, 4, true);
    h_plan.set(3, 0, true);
    h_plan.set(3, 1, true);
    h_plan.set(3, 2, true);
    h_plan.set(3, 4, true);
    let p_code = BinaryCode::from_parity_check(&h_plan).unwrap();
    let plan = BinaryRecoveryPlan::new(&p_code, &[0, 1]).unwrap();
    let mut p_ws = plan.workspace().unwrap();

    let mut p_out = [Elem::<Gf1>::ONE; 5];
    assert_eq!(
        plan.recover_into(
            &[
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
            ],
            &mut p_out,
            &mut p_ws,
        ),
        Err(Error::InconsistentObservations)
    );
    assert_eq!(p_out, [Elem::<Gf1>::ONE; 5]);

    let cw_ok = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
    ];
    let mut rx_ok = cw_ok;
    rx_ok[0] = Elem::<Gf1>::ZERO;
    rx_ok[1] = Elem::<Gf1>::ONE;
    let rep = plan.recover_into(&rx_ok, &mut p_out, &mut p_ws).unwrap();
    assert_eq!(
        rep,
        RecoveryReport {
            erased_count: 2,
            peeled_count: 0,
            residual_unknowns: 2,
            residual_rows: 3,
        }
    );
    assert_eq!(p_out, cw_ok);
}

#[test]
fn rate_matching_transactionality_and_harq_widening() {
    let sched = RateSchedule::from_indices(4, &[3, 1, 3, 3]).unwrap();
    let sh = Shortening::new(4, &[0]).unwrap();
    let plan = RatePlan::new(sched, Shortening::new(4, &[0]).unwrap()).unwrap();

    // transmit_* checks shortening filler & invalid bit before writing out.
    let mut tx_elem = [Elem::<Gf1>::ONE; 4];
    assert_eq!(
        transmit_binary_into(
            &plan,
            &[
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
            ],
            &mut tx_elem,
        ),
        Err(Error::FillerMismatch { coordinate: 0 })
    );
    assert_eq!(tx_elem, [Elem::<Gf1>::ONE; 4]);

    let mut tx_bits = [7u8; 4];
    assert_eq!(
        transmit_bits_into(&plan, &[1, 0, 2, 0], &mut tx_bits),
        Err(Error::InvalidBit { index: 2, value: 2 })
    );
    assert_eq!(tx_bits, [7u8; 4]);
    assert_eq!(
        transmit_bits_into(&plan, &[1, 0, 1, 0], &mut tx_bits),
        Err(Error::FillerMismatch { coordinate: 0 })
    );
    assert_eq!(tx_bits, [7u8; 4]);

    // Global transactionality in dematch_binary_into & dematch_qary_into.
    let mut dm_bin = [55i8; 4];
    assert_eq!(
        dematch_binary_into(
            &plan,
            &[<i8 as Llr>::INFINITY, 9, -<i8 as Llr>::INFINITY, 1],
            &mut dm_bin,
        ),
        Err(Error::ContradictoryEvidence { coordinate: 3 })
    );
    assert_eq!(dm_bin, [55i8; 4]);

    let q_rx_bad = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    let mut dm_q = [77.0f32; 16];
    assert_eq!(
        dematch_qary_into(&plan, q_rx_bad.as_view(), &mut dm_q),
        Err(Error::ContradictoryEvidence { coordinate: 3 })
    );
    assert_eq!(dm_q, [77.0f32; 16]);

    // BinaryHarq widening (i8 / i16) + transactional rollback across all rejections.
    let mut harq8 = BinaryHarq::<i8>::new(Shortening::new(4, &[0]).unwrap()).unwrap();
    let r_13 = RateSchedule::keep(4, &[1, 3]).unwrap();
    let r_3 = RateSchedule::keep(4, &[3]).unwrap();
    harq8.combine(&r_13, &[-5, 60]).unwrap();
    harq8.combine(&r_3, &[60]).unwrap();
    assert_eq!(harq8.channel()[3], 63);
    harq8.combine(&r_3, &[-60]).unwrap();
    assert_eq!(harq8.channel()[3], 60);

    let snap_rounds = harq8.rounds();
    let snap_chan = harq8.channel().to_vec();
    assert_eq!(
        harq8.combine(&RateSchedule::identity(5).unwrap(), &[0; 5]),
        Err(Error::IncompatibleRound)
    );
    assert_eq!(
        harq8.combine(&RateSchedule::identity(4).unwrap(), &[0; 4]),
        Err(Error::RateMatch(RateMatchError::ShortenedTransmitted {
            index: 0,
        }))
    );
    harq8.combine(&r_3, &[<i8 as Llr>::INFINITY]).unwrap();
    let snap_rounds2 = harq8.rounds();
    let snap_chan2 = harq8.channel().to_vec();
    assert_eq!(
        harq8.combine(&r_13, &[4, -<i8 as Llr>::INFINITY]),
        Err(Error::ContradictoryEvidence { coordinate: 3 })
    );
    assert_eq!(harq8.rounds(), snap_rounds2);
    assert_eq!(harq8.channel(), snap_chan2.as_slice());
    assert_eq!(harq8.observation_count(1), 1);
    assert_ne!(snap_rounds, snap_rounds2);
    assert_ne!(snap_chan, snap_chan2);

    let mut harq16 = BinaryHarq::<i16>::new(Shortening::new(1, &[]).unwrap()).unwrap();
    let id1 = RateSchedule::identity(1).unwrap();
    harq16.combine(&id1, &[16_000]).unwrap();
    harq16.combine(&id1, &[16_000]).unwrap();
    assert_eq!(harq16.channel()[0], 16_383);
    harq16.combine(&id1, &[-16_000]).unwrap();
    assert_eq!(harq16.channel()[0], 16_000);

    // QaryHarq transactional rollback.
    let mut q_harq = QaryHarq::<Gf4>::new(sh).unwrap();
    let q_ok = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0,
        f32::NEG_INFINITY,
        -1.0,
        -2.0,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    q_harq.combine(&r_13, q_ok.as_view()).unwrap();
    let q_snap = q_harq.channel().as_slice().to_vec();
    let q_bad = QarySlab::<Gf4>::from_log_likelihoods(&[
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    assert_eq!(
        q_harq.combine(&r_13, q_bad.as_view()),
        Err(Error::ContradictoryEvidence { coordinate: 1 })
    );
    assert_eq!(q_harq.rounds(), 1);
    assert_eq!(q_harq.channel().as_slice(), q_snap.as_slice());
}

#[test]
fn gldpc_canonicalization_expanded_and_component_map_oracle() {
    // Unsorted socket canonicalization matches pre-permuted sorted sockets.
    let h74 = LocalCode::hamming(3).unwrap();
    let mut h_loc = BitMatrix::zeros(2, 4).unwrap();
    h_loc.set(0, 0, true);
    h_loc.set(0, 1, true);
    h_loc.set(1, 1, true);
    h_loc.set(1, 2, true);
    h_loc.set(1, 3, true);
    let comp_loc = LocalCode::from_parity_check(h_loc).unwrap();
    let g_unsorted = GeneralizedCode::new(6, &[(&[4, 1, 5, 0], comp_loc)]).unwrap();
    assert_eq!(
        g_unsorted.super_graph().check_neighbors(0),
        Some(&[0u32, 1, 4, 5][..])
    );

    let mut h_sorted = BitMatrix::zeros(2, 4).unwrap();
    h_sorted.set(0, 2, true);
    h_sorted.set(0, 1, true);
    h_sorted.set(1, 1, true);
    h_sorted.set(1, 3, true);
    h_sorted.set(1, 0, true);
    let comp_sorted = LocalCode::from_parity_check(h_sorted).unwrap();
    let g_sorted = GeneralizedCode::new(6, &[(&[0, 1, 4, 5], comp_sorted)]).unwrap();
    assert_eq!(g_unsorted, g_sorted);

    // Expanded SPC BP decoder works in no_std.
    let graph = TannerGraph::from_csr(
        13,
        &[0, 7, 14],
        &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
    )
    .unwrap();
    let gldpc = GeneralizedCode::homogeneous(graph, h74).unwrap();
    let exp_dec = gldpc
        .expanded_decoder::<f32>(SingleParity::sum_product(), Schedule::Layered, 12)
        .unwrap();
    let mut exp_ws = exp_dec.workspace().unwrap();
    let expected = [1u8, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
    let mut exp_obs: Vec<f32> = expected
        .iter()
        .map(|&b| if b == 0 { 5.0 } else { -5.0 })
        .collect();
    exp_obs[1] = 0.4;
    let mut exp_out = [0u8; 13];
    assert!(
        exp_dec
            .decode_bits_into(&exp_obs, &mut exp_out, &mut exp_ws)
            .unwrap()
            .is_verified()
    );
    assert_eq!(exp_out, expected);

    #[cfg(feature = "std")]
    {
        fn logaddexp(a: f64, b: f64) -> f64 {
            if a == f64::NEG_INFINITY {
                b
            } else if b == f64::NEG_INFINITY {
                a
            } else {
                let m = a.max(b);
                m + (-(a - b).abs()).exp().ln_1p()
            }
        }

        fn check_map_oracle<L: Llr>(comp: &LocalCode, obs: &[L], scale: f32) {
            let d = comp.width();
            let sockets: Vec<u32> = (0..u32::try_from(d).unwrap()).collect();
            let code = GeneralizedCode::new(d, &[(&sockets, comp.clone())]).unwrap();
            let mut dec = code
                .component_decoder::<L>(scale, Schedule::Flooding, 1)
                .unwrap();
            dec.set_early_termination(false);
            let mut ws = dec.workspace().unwrap();
            let mut hard = vec![0u8; d];
            dec.decode_bits_into(obs, &mut hard, &mut ws).unwrap();
            let post = ws.aposteriori().unwrap();

            let mut codewords = Vec::new();
            for pat in 0..(1usize << d) {
                let cw: Vec<u8> = (0..d)
                    .map(|i| u8::try_from((pat >> i) & 1).unwrap())
                    .collect();
                if comp.contains_bits(&cw) {
                    codewords.push(cw);
                }
            }
            assert_eq!(codewords.len(), 16);

            let scale_f64 = f64::from(scale);
            let mut w0 = vec![0.0f64; d];
            let mut w1 = vec![0.0f64; d];
            for (i, &raw) in obs.iter().enumerate() {
                let c = raw.canonicalize();
                if c == L::INFINITY {
                    w0[i] = 0.0;
                    w1[i] = f64::NEG_INFINITY;
                } else if c == L::INFINITY.neg_sat() {
                    w0[i] = f64::NEG_INFINITY;
                    w1[i] = 0.0;
                } else {
                    let ell = f64::from(c.to_f32()) / scale_f64;
                    w0[i] = 0.0f64.min(ell);
                    w1[i] = 0.0f64.min(-ell);
                }
            }
            let bound = f64::from(L::MAX.to_f32());
            for i in 0..d {
                let mut z0 = f64::NEG_INFINITY;
                let mut z1 = f64::NEG_INFINITY;
                for cw in &codewords {
                    let mut acc = 0.0f64;
                    let mut ok = true;
                    for (j, &bit) in cw.iter().enumerate() {
                        if j == i {
                            continue;
                        }
                        let w = if bit == 0 { w0[j] } else { w1[j] };
                        if w == f64::NEG_INFINITY {
                            ok = false;
                            break;
                        }
                        acc += w;
                    }
                    if ok {
                        if cw[i] == 0 {
                            z0 = logaddexp(z0, acc);
                        } else {
                            z1 = logaddexp(z1, acc);
                        }
                    }
                }
                let ext = match (z0.is_finite(), z1.is_finite()) {
                    (true, false) => L::INFINITY,
                    (false, true) => L::INFINITY.neg_sat(),
                    (true, true) => {
                        let v = ((z0 - z1) * scale_f64).clamp(-bound, bound);
                        L::from_f32(v as f32).canonicalize()
                    }
                    (false, false) => panic!("feasible test case expected"),
                };
                assert_eq!(post[i], obs[i].canonicalize().add_sat(ext));
            }
        }

        let h74_oracle = LocalCode::hamming(3).unwrap();
        let h84_oracle = LocalCode::extended_hamming(3).unwrap();
        check_map_oracle(
            &h74_oracle,
            &[1.2f32, -0.7, 0.35, 2.1, -1.4, 0.0, 0.85],
            1.0,
        );
        check_map_oracle(
            &h84_oracle,
            &[-0.6f32, 1.3, -1.1, 0.4, 0.9, -2.0, 1.7, -0.25],
            0.5,
        );
        check_map_oracle(
            &h74_oracle,
            &[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                0.0,
            ],
            1.0,
        );
        check_map_oracle(&h74_oracle, &[6i8, -128, 3, 12, -5, 0, 8], 4.0);
        check_map_oracle(
            &h84_oracle,
            &[-45i16, 85, -70, 30, 60, -130, 115, -18],
            64.0,
        );

        // InfeasibleComponent rollback and replay.
        let comp_dec = gldpc
            .component_decoder::<f32>(1.0, Schedule::Layered, 10)
            .unwrap();
        let mut comp_ws = comp_dec.workspace().unwrap();
        let mut soft_out = [Elem::<Gf1>::ZERO; 13];
        assert!(
            comp_dec
                .decode_soft_into(&[3.0; 13], &mut soft_out, &mut comp_ws)
                .unwrap()
                .is_verified()
        );
        assert!(comp_ws.aposteriori().is_some());

        let sentinel = [Elem::<Gf1>::ONE; 13];
        let mut fail_out = sentinel;
        let inf_obs = [
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            3.0,
            3.0,
            3.0,
            3.0,
            3.0,
            3.0,
        ];
        assert_eq!(
            comp_dec.decode_soft_into(&inf_obs, &mut fail_out, &mut comp_ws),
            Err(Error::InfeasibleComponent { degree: 7 })
        );
        assert_eq!(fail_out, sentinel);
        assert!(comp_ws.aposteriori().is_none());

        assert!(
            comp_dec
                .decode_soft_into(&exp_obs, &mut fail_out, &mut comp_ws)
                .unwrap()
                .is_verified()
        );
    }
}

#[test]
fn sliding_window_causality_flush_empty_checks_and_qary() {
    let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
    let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
    let sc_bin = SpatialCode::couple_binary(
        &[b0.clone(), b1.clone()],
        6,
        3,
        CouplingBoundary::Terminated,
    )
    .unwrap();
    let sc_tb = SpatialCode::couple_binary(&[b0, b1], 4, 3, CouplingBoundary::TailBiting).unwrap();

    assert_eq!(
        BinaryWindowPlan::new(&sc_tb, 2).unwrap_err(),
        Error::UnsupportedWindowBoundary
    );
    assert_eq!(
        BinaryWindowPlan::new(&sc_bin, 0).unwrap_err(),
        Error::InvalidWindow {
            width: 0,
            memory: 1
        }
    );
    assert_eq!(
        BinaryWindowPlan::new(&sc_bin, 1).unwrap_err(),
        Error::InvalidWindow {
            width: 1,
            memory: 1
        }
    );

    // Binary causality non-leakage proof: perturbing >= t + W leaves committed 0..=t bit-identical.
    let width = 2;
    let plan = BinaryWindowPlan::new(&sc_bin, width).unwrap();
    let dec = BinaryWindowDecoder::<f32>::new(
        &sc_bin,
        &plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        6,
    )
    .unwrap();
    let mut ws_a = dec.workspace().unwrap();
    let mut ws_b = dec.workspace().unwrap();
    let base_obs: Vec<f32> = (0..sc_bin.length())
        .map(|i| if i.is_multiple_of(3) { -0.3 } else { 1.5 })
        .collect();
    let mut out_a = vec![0u8; sc_bin.length()];
    dec.decode_bits_into(&base_obs, &mut out_a, &mut ws_a)
        .unwrap();

    let sec_vars = sc_bin.section_variables();
    for t in 0..(sc_bin.coupling_length() - width) {
        let mut perturbed = base_obs.clone();
        let future_start = (t + width) * sec_vars;
        for (idx, slot) in perturbed[future_start..].iter_mut().enumerate() {
            *slot = if idx.is_multiple_of(2) { -12.0 } else { 12.0 };
        }
        let mut out_b = vec![0u8; sc_bin.length()];
        dec.decode_bits_into(&perturbed, &mut out_b, &mut ws_b)
            .unwrap();
        let commit_end = (t + 1) * sec_vars;
        assert_eq!(out_a[..commit_end], out_b[..commit_end]);
    }

    // Termination flush recovers last-section errors via trailing check sections.
    let fb0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 0)]).unwrap();
    let fb1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0)]).unwrap();
    let sc_flush =
        SpatialCode::couple_binary(&[fb0, fb1], 4, 1, CouplingBoundary::Terminated).unwrap();
    let f_plan = BinaryWindowPlan::new(&sc_flush, 2).unwrap();
    let f_dec = BinaryWindowDecoder::<f32>::new(
        &sc_flush,
        &f_plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        10,
    )
    .unwrap();
    let mut f_ws = f_dec.workspace().unwrap();
    let mut f_obs = vec![6.0f32; sc_flush.length()];
    let last_start = 3 * sc_flush.section_variables();
    f_obs[last_start] = -2.5;
    f_obs[last_start + 1] = -2.5;
    let mut f_out = vec![1u8; sc_flush.length()];
    assert!(
        f_dec
            .decode_bits_into(&f_obs, &mut f_out, &mut f_ws)
            .unwrap()
            .is_verified()
    );
    assert_eq!(f_out, vec![0u8; sc_flush.length()]);

    // Empty-check window.
    let empty_b = Protograph::<()>::from_entries(1, 2, &[]).unwrap();
    let sc_empty = SpatialCode::couple_binary(
        &[empty_b.clone(), empty_b],
        3,
        2,
        CouplingBoundary::Terminated,
    )
    .unwrap();
    let e_plan = BinaryWindowPlan::new(&sc_empty, 2).unwrap();
    let e_dec = BinaryWindowDecoder::<f32>::new(
        &sc_empty,
        &e_plan,
        SingleParity::min_sum(),
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let mut e_ws = e_dec.workspace().unwrap();
    let mut e_obs = vec![2.0f32; sc_empty.length()];
    e_obs[1] = -2.0;
    let mut e_out = vec![0u8; sc_empty.length()];
    assert!(
        e_dec
            .decode_bits_into(&e_obs, &mut e_out, &mut e_ws)
            .unwrap()
            .is_verified()
    );
    assert_eq!(e_out[1], 1);

    // Q-ary sliding-window causality & termination flush.
    let w1 = Weighted::new(Elem::<Gf4>::ONE).unwrap();
    let w2 = Weighted::new(Elem::<Gf4>::from_index(2).unwrap()).unwrap();
    let qb0 =
        Protograph::<Weighted<Gf4>>::from_weighted_entries(1, 2, &[(0, 0, 0, w1), (0, 1, 1, w2)])
            .unwrap();
    let qb1 =
        Protograph::<Weighted<Gf4>>::from_weighted_entries(1, 2, &[(0, 0, 1, w2), (0, 1, 0, w1)])
            .unwrap();
    let sc_q =
        SpatialCode::couple_weighted(&[qb0, qb1], 6, 3, CouplingBoundary::Terminated).unwrap();
    let q_plan = QaryWindowPlan::new(&sc_q, 2).unwrap();
    let q_dec =
        QaryWindowDecoder::<Gf4>::new(&sc_q, &q_plan, Algorithm::SumProduct, Schedule::Layered, 6)
            .unwrap();
    let mut q_ws_a = q_dec.workspace().unwrap();
    let mut q_ws_b = q_dec.workspace().unwrap();
    let q_sec_vars = sc_q.section_variables();
    let order = 4usize;

    let mut q_base_raw = vec![0.0f32; sc_q.length() * order];
    for (i, row) in q_base_raw.chunks_exact_mut(order).enumerate() {
        if i.is_multiple_of(3) {
            row.copy_from_slice(&[-0.2, 0.0, -3.0, -3.0]);
        } else {
            row.copy_from_slice(&[0.0, -2.5, -2.5, -2.5]);
        }
    }
    let q_slab_a = QarySlab::<Gf4>::from_log_likelihoods(&q_base_raw).unwrap();
    let mut q_out_a = vec![Elem::<Gf4>::ZERO; sc_q.length()];
    q_dec
        .decode_soft_into(q_slab_a.as_view(), &mut q_out_a, &mut q_ws_a)
        .unwrap();

    for t in 0..(sc_q.coupling_length() - width) {
        let mut perturbed = q_base_raw.clone();
        let future_start = (t + width) * q_sec_vars;
        for (idx, row) in perturbed[future_start * order..]
            .chunks_exact_mut(order)
            .enumerate()
        {
            row.fill(-8.0);
            row[(idx % 3) + 1] = 0.0;
        }
        let q_slab_b = QarySlab::<Gf4>::from_log_likelihoods(&perturbed).unwrap();
        let mut q_out_b = vec![Elem::<Gf4>::ZERO; sc_q.length()];
        q_dec
            .decode_soft_into(q_slab_b.as_view(), &mut q_out_b, &mut q_ws_b)
            .unwrap();
        let commit_end = (t + 1) * q_sec_vars;
        assert_eq!(q_out_a[..commit_end], q_out_b[..commit_end]);
    }
}

#[test]
fn all_error_variants_constructed_by_public_apis() {
    // 1. Graph(_)
    let err_graph = BinaryCode::from_csr(4, &[], &[]).unwrap_err();
    assert!(matches!(
        err_graph,
        Error::Graph(GraphError::CsrOffsetsEmpty)
    ));

    // 2. Matrix(_)
    let sing_cert = BinaryCode::from_csr(4, &[0, 2, 4], &[0, 1, 2, 3])
        .unwrap()
        .certify()
        .unwrap();
    let err_matrix = BinaryEncoder::systematic(&sing_cert, &[0, 1]).unwrap_err();
    assert_eq!(err_matrix, Error::Matrix(CodeError::NotInformationSet));
    assert!(err_matrix.source().is_some());

    // 3. Metric(_)
    let code32 = WeightedCode::<Gf32Tower>::from_csr(0, &[0], &[], &[]).unwrap();
    let err_metric =
        QaryDecoder::new(&code32, Algorithm::SumProduct, Schedule::Flooding, 2).unwrap_err();
    assert_eq!(
        err_metric,
        Error::Metric(MetricError::OrderTooLarge {
            order: Gf32Tower::ORDER
        })
    );
    assert!(err_metric.source().is_some());

    // 4. RateMatch(_)
    let err_ratematch = RatePlan::new(
        RateSchedule::identity(4).unwrap(),
        Shortening::new(5, &[]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err_ratematch,
        Error::RateMatch(RateMatchError::LengthMismatch {
            expected: 5,
            got: 4
        })
    );
    assert!(err_ratematch.source().is_some());

    // 5. BeliefPropagation(_)
    let rep2 = BinaryCode::from_csr(2, &[0, 2], &[0, 1]).unwrap();
    let err_bp = BinaryDecoder::<f32>::new(
        &rep2,
        SingleParity::sum_product(),
        Schedule::LayeredWindow { span: 0 },
        4,
    )
    .unwrap_err();
    assert_eq!(
        err_bp,
        Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
    );
    assert!(err_bp.source().is_some());

    // 6. Capacity { .. }
    let err_capacity = Protograph::<()>::from_shift_matrix(usize::MAX, 2, &[]).unwrap_err();
    assert_eq!(
        err_capacity,
        Error::Capacity {
            rows: usize::MAX,
            cols: 2
        }
    );
    assert!(err_capacity.source().is_none());

    // 7. Allocation { .. } (triggered cleanly via Layout::array overflow in BatchWorkspace::new with vars = 0)
    let empty_bin = BinaryCode::from_csr(0, &[0], &[]).unwrap();
    let empty_dec =
        BinaryDecoder::<f32>::new(&empty_bin, SingleParity::min_sum(), Schedule::Flooding, 1)
            .unwrap();
    let err_alloc = BatchWorkspace::new(&empty_dec, isize::MAX as usize).unwrap_err();
    assert!(matches!(err_alloc, Error::Allocation { .. }));

    // 8. InvalidLift { .. }
    let p_one = Protograph::<()>::from_entries(1, 1, &[(0, 0, 0)]).unwrap();
    let err_lift = p_one.lift_binary(0).unwrap_err();
    assert_eq!(err_lift, Error::InvalidLift { lift: 0 });

    // 9. InvalidShift { .. }
    let err_shift = Protograph::<()>::from_shift_matrix(1, 1, &[-2]).unwrap_err();
    assert_eq!(err_shift, Error::InvalidShift { shift: -2, lift: 0 });

    // 10. InvalidCoupling { .. }
    let err_coupling =
        SpatialCode::<BinaryCode>::couple_binary(&[], 2, 2, CouplingBoundary::Terminated)
            .unwrap_err();
    assert_eq!(
        err_coupling,
        Error::InvalidCoupling {
            length: 2,
            memory: 0
        }
    );

    // 11. InvalidDegree { .. }
    let err_degree = peg_binary(2, &[3], 0).unwrap_err();
    assert_eq!(
        err_degree,
        Error::InvalidDegree {
            variable: 0,
            degree: 3,
            checks: 2
        }
    );
    assert_eq!(
        peg_weighted::<Gf256>(2, &[3], 0).unwrap_err(),
        Error::InvalidDegree {
            variable: 0,
            degree: 3,
            checks: 2
        }
    );

    // 12. InvalidHammingOrder { .. }
    let err_hamming = LocalCode::hamming(1).unwrap_err();
    assert_eq!(err_hamming, Error::InvalidHammingOrder { order: 1 });

    // 13. ComponentWidth { .. }
    let h74 = LocalCode::hamming(3).unwrap();
    let err_comp_width = GeneralizedCode::new(4, &[(&[0, 1, 2], h74.clone())]).unwrap_err();
    assert_eq!(
        err_comp_width,
        Error::ComponentWidth {
            check: 0,
            degree: 3,
            width: 7
        }
    );

    // 14, 15, 16: ComponentStateSpace, AmbiguousComponentRule, InfeasibleComponent (std-gated)
    #[cfg(feature = "std")]
    {
        let over_rank = MAX_COMPONENT_RANK + 1;
        let over_width = over_rank + 1;
        let mut h_over = BitMatrix::zeros(over_rank, over_width).unwrap();
        for r in 0..over_rank {
            h_over.set(r, r, true);
            h_over.set(r, over_width - 1, true);
        }
        let over_comp = LocalCode::from_parity_check(h_over).unwrap();
        let over_sockets: Vec<u32> = (0..u32::try_from(over_width).unwrap()).collect();
        let over_code = GeneralizedCode::new(over_width, &[(&over_sockets, over_comp)]).unwrap();
        let err_state_space = over_code
            .component_decoder::<f32>(1.0, Schedule::Layered, 4)
            .unwrap_err();
        assert_eq!(
            err_state_space,
            Error::ComponentStateSpace {
                degree: over_width,
                rank: over_rank
            }
        );

        let spc7 = LocalCode::single_parity(7).unwrap();
        let ambig_code = GeneralizedCode::new(
            14,
            &[
                (&[0, 1, 2, 3, 4, 5, 6], h74.clone()),
                (&[7, 8, 9, 10, 11, 12, 13], spc7),
            ],
        )
        .unwrap();
        let err_ambig = ambig_code
            .component_decoder::<f32>(1.0, Schedule::Layered, 4)
            .unwrap_err();
        assert_eq!(err_ambig, Error::AmbiguousComponentRule { degree: 7 });

        let single_gldpc = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        let cdec = single_gldpc
            .component_decoder::<f32>(1.0, Schedule::Flooding, 2)
            .unwrap();
        let mut cws = cdec.workspace().unwrap();
        let mut cout = [0u8; 7];
        let err_infeasible = cdec
            .decode_bits_into(
                &[
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::INFINITY,
                ],
                &mut cout,
                &mut cws,
            )
            .unwrap_err();
        assert_eq!(err_infeasible, Error::InfeasibleComponent { degree: 7 });
        assert!(!format!("{err_state_space}").is_empty());
        assert!(!format!("{err_ambig}").is_empty());
        assert!(!format!("{err_infeasible}").is_empty());
    }

    // 17. InvalidWindow { .. }
    let sc_b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
    let sc_b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
    let sc_term = SpatialCode::couple_binary(
        &[sc_b0.clone(), sc_b1.clone()],
        4,
        2,
        CouplingBoundary::Terminated,
    )
    .unwrap();
    let err_window = BinaryWindowPlan::new(&sc_term, 1).unwrap_err();
    assert_eq!(
        err_window,
        Error::InvalidWindow {
            width: 1,
            memory: 1
        }
    );

    // 18. UnsupportedWindowBoundary
    let sc_tb =
        SpatialCode::couple_binary(&[sc_b0, sc_b1], 3, 2, CouplingBoundary::TailBiting).unwrap();
    let err_boundary = BinaryWindowPlan::new(&sc_tb, 2).unwrap_err();
    assert_eq!(err_boundary, Error::UnsupportedWindowBoundary);

    // 19. InvalidBit { .. }
    let mut word2 = [Elem::<Gf1>::ZERO; 2];
    let err_bit = bits_to_word_into(&[0, 2], &mut word2).unwrap_err();
    assert_eq!(err_bit, Error::InvalidBit { index: 1, value: 2 });

    // 20. FillerMismatch { .. }
    let r_plan = RatePlan::new(
        RateSchedule::keep(3, &[0, 1]).unwrap(),
        Shortening::new(3, &[2]).unwrap(),
    )
    .unwrap();
    let mut tx_b = [0u8; 2];
    let err_filler = transmit_bits_into(&r_plan, &[0, 1, 1], &mut tx_b).unwrap_err();
    assert_eq!(err_filler, Error::FillerMismatch { coordinate: 2 });

    // 21. IncompatibleRound
    let mut harq = BinaryHarq::<f32>::new(Shortening::new(2, &[]).unwrap()).unwrap();
    let err_incompat = harq
        .combine(&RateSchedule::identity(3).unwrap(), &[1.0; 3])
        .unwrap_err();
    assert_eq!(err_incompat, Error::IncompatibleRound);

    // 22. EvidenceCapacity (64 * 16_384 == MAX_EVIDENCE_OBS == 1 << 20, then +1 triggers overflow)
    let mut harq_cap = BinaryHarq::<f32>::new(Shortening::new(1, &[]).unwrap()).unwrap();
    let batch_idx = vec![0u32; 16_384];
    let batch_sched = RateSchedule::from_indices(1, &batch_idx).unwrap();
    let batch_rx = vec![0.25f32; 16_384];
    for _ in 0..64 {
        harq_cap.combine(&batch_sched, &batch_rx).unwrap();
    }
    assert_eq!(harq_cap.observation_count(0), MAX_EVIDENCE_OBS);
    let err_ev_cap = harq_cap
        .combine(&RateSchedule::identity(1).unwrap(), &[1.0])
        .unwrap_err();
    assert_eq!(err_ev_cap, Error::EvidenceCapacity);
    assert_eq!(harq_cap.rounds(), 64);

    // 23. ContradictoryEvidence { .. }
    let rep_plan = RatePlan::unshortened(RateSchedule::from_indices(2, &[0, 0]).unwrap()).unwrap();
    let mut dm_out = [0.0f32; 2];
    let err_contra =
        dematch_binary_into(&rep_plan, &[f32::INFINITY, f32::NEG_INFINITY], &mut dm_out)
            .unwrap_err();
    assert_eq!(err_contra, Error::ContradictoryEvidence { coordinate: 0 });

    // 24. InconsistentObservations
    let edec = BinaryErasureDecoder::new(&rep2);
    let mut ews = edec.workspace().unwrap();
    let mut eout = [Elem::<Gf1>::ZERO; 2];
    let err_inconsistent = edec
        .recover_into(
            &[Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO],
            &[],
            &mut eout,
            &mut ews,
        )
        .unwrap_err();
    assert_eq!(err_inconsistent, Error::InconsistentObservations);

    // 25. Underdetermined { .. }
    let err_underdet = BinaryRecoveryPlan::new(&rep2, &[0, 1]).unwrap_err();
    assert_eq!(
        err_underdet,
        Error::Underdetermined {
            unknowns: 2,
            rank: 1
        }
    );

    // 26. NonzeroCsrStart { .. }
    let err_nonzero_start = BinaryCode::from_csr(4, &[1, 2], &[0]).unwrap_err();
    assert_eq!(err_nonzero_start, Error::NonzeroCsrStart { actual: 1 });
    assert!(err_nonzero_start.source().is_none());

    // 27. TrailingCsrEntries { .. }
    let err_trailing_csr = BinaryCode::from_csr(4, &[0, 2], &[0, 1, 2]).unwrap_err();
    assert_eq!(
        err_trailing_csr,
        Error::TrailingCsrEntries {
            expected: 2,
            actual: 3
        }
    );
    assert!(err_trailing_csr.source().is_none());

    // Verify Display output is non-empty across all 24 always-available variants.
    for err in [
        &err_graph,
        &err_matrix,
        &err_metric,
        &err_ratematch,
        &err_bp,
        &err_capacity,
        &err_alloc,
        &err_lift,
        &err_shift,
        &err_coupling,
        &err_degree,
        &err_hamming,
        &err_comp_width,
        &err_window,
        &err_boundary,
        &err_bit,
        &err_filler,
        &err_incompat,
        &err_ev_cap,
        &err_contra,
        &err_inconsistent,
        &err_underdet,
        &err_nonzero_start,
        &err_trailing_csr,
    ] {
        assert!(!format!("{err}").is_empty());
    }
}

#[test]
fn strict_csr_bounds_diagnostics_across_constructors() {
    let w1 = Weighted::new(Elem::<Gf4>::ONE).unwrap();
    let cases: [(&[usize], &[u32], Error); 7] = [
        (&[], &[], Error::Graph(GraphError::CsrOffsetsEmpty)),
        (&[1, 2], &[0], Error::NonzeroCsrStart { actual: 1 }),
        (
            &[0, 2, 1],
            &[0, 1],
            Error::Graph(GraphError::CsrOffsetsNotMonotone {
                row: 2,
                previous: 2,
                current: 1,
            }),
        ),
        (
            &[0, 3],
            &[0, 1],
            Error::Graph(GraphError::CsrRowRangePastEnd {
                row: 0,
                end: 3,
                len: 2,
            }),
        ),
        (
            &[0, 1, 4, 5],
            &[0, 1],
            Error::Graph(GraphError::CsrRowRangePastEnd {
                row: 1,
                end: 4,
                len: 2,
            }),
        ),
        (
            &[0],
            &[0],
            Error::TrailingCsrEntries {
                expected: 0,
                actual: 1,
            },
        ),
        (
            &[0, 2],
            &[0, 1, 2],
            Error::TrailingCsrEntries {
                expected: 2,
                actual: 3,
            },
        ),
    ];

    for (offsets, vars, expected) in cases {
        let weights = vec![w1; vars.len()];
        assert_eq!(
            BinaryCode::from_csr(4, offsets, vars).unwrap_err(),
            expected
        );
        assert_eq!(
            BinaryCode::from_logical_csr(4, offsets, vars).unwrap_err(),
            expected
        );
        assert_eq!(
            WeightedCode::<Gf4>::from_csr(4, offsets, vars, &weights).unwrap_err(),
            expected
        );
        assert_eq!(
            WeightedCode::<Gf4>::from_logical_csr(4, offsets, vars, &weights).unwrap_err(),
            expected
        );
    }
}
