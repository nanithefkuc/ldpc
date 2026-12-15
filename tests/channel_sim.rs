//! Verification tests driving `ldpc` codecs through `wchannel` + `softmetric::channel`.
#![forbid(unsafe_code)]

use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use fgf::binary::Polynomial;
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FieldElem, FiniteField};
use fgraph::topology::TannerGraph;
use ldpc::code::{bits_to_word_into, word_to_bits_into};
#[cfg(feature = "std")]
use ldpc::component::ComponentDecoder;
use ldpc::component::{GeneralizedCode, LocalCode};
use ldpc::construction::{
    CouplingBoundary, Protograph, SpatialCode, peg_weighted, wifi_802_11n_rate_half,
};
use ldpc::decode::{BinaryDecoder, QaryDecoder};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::rate::{BinaryHarq, RatePlan, transmit_bits_into};
use ldpc::recover::{
    BinaryErasureDecoder, BinaryRecoveryPlan, WeightedErasureDecoder, WeightedRecoveryPlan,
};
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan};
use linear_code::code::{Code, Dimension, Gf1, Membership};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::channel::{awgn_llr_into, bec_llr_into, bsc_llr_into};
use softmetric::qary::QarySlab;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::{Bec, Bits, Bsc};
use wchannel::observation::BiAwgn;
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, Seed};
use wchannel::symbol::SymbolChannel;

type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

fn seeded_bits(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn noisy_bpsk_llrs(bits: &[u8], sigma: f32, seed: u64) -> Vec<f32> {
    let mut ch = BiAwgn::new(Seed::new(seed).stream(0), sigma).unwrap();
    let received = ch.apply(Bits::unpacked(bits)).unwrap();
    let mut llrs = vec![0.0f32; bits.len()];
    awgn_llr_into(&received, ch.variance(), &mut llrs);
    llrs
}

#[test]
fn wifi_biawgn_and_bsc_recovery() {
    let wifi = wifi_802_11n_rate_half();
    let info_set: Vec<usize> = (0..wifi.dimension()).collect();
    let enc = BinaryEncoder::systematic(&wifi, &info_set).unwrap();
    let mut enc_ws = enc.workspace().unwrap();
    let msg = seeded_bits(wifi.dimension(), 0x5749_4649_4D53_4730);
    let mut cw = vec![0u8; wifi.length()];
    enc.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();

    // 1. BI-AWGN from coded Eb/N0 = 5.0 dB at rate 1/2.
    let mut awgn =
        BiAwgn::from_eb_n0_db(Seed::new(0x5749_4649_4542_4E30).stream(0), 5.0, 0.5).unwrap();
    let rx_awgn = awgn.apply(Bits::unpacked(&cw)).unwrap();
    let mut llrs = vec![0.0f32; cw.len()];
    awgn_llr_into(&rx_awgn, awgn.variance(), &mut llrs);
    let awgn_errors = llrs
        .iter()
        .zip(&cw)
        .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
        .count();
    assert!(
        awgn_errors > 0,
        "BI-AWGN at 5 dB must produce channel bit errors"
    );

    for rule in [
        SingleParity::sum_product(),
        SingleParity::normalized_min_sum(0.75),
    ] {
        let dec = BinaryDecoder::<f32>::new(wifi.inner(), rule, Schedule::Layered, 25).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut decoded = vec![0u8; cw.len()];
        let out = dec.decode_bits_into(&llrs, &mut decoded, &mut ws).unwrap();
        assert!(out.is_verified());
        assert_eq!(decoded, cw);
    }

    let q8 = UniformQuantizer::<i8>::new(4.0);
    let mut llrs_i8 = vec![0i8; cw.len()];
    q8.quantize_into(&llrs, &mut llrs_i8);
    let dec_i8 = BinaryDecoder::<i8>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        25,
    )
    .unwrap();
    let mut ws_i8 = dec_i8.workspace().unwrap();
    let mut decoded_i8 = vec![0u8; cw.len()];
    let out_i8 = dec_i8
        .decode_bits_into(&llrs_i8, &mut decoded_i8, &mut ws_i8)
        .unwrap();
    assert!(out_i8.is_verified());
    assert_eq!(decoded_i8, cw);

    // 2. BSC crossover p = 0.015.
    let p = 0.015;
    let mut bsc = Bsc::new(Seed::new(0x5749_4649_4253_4330).stream(0), p).unwrap();
    let mut rx_bsc = vec![0u8; cw.len()];
    let flips = bsc.apply_into(Bits::unpacked(&cw), &mut rx_bsc).unwrap();
    assert!(flips > 0, "BSC must flip at least one bit");

    let mut bsc_llrs = vec![0.0f32; cw.len()];
    bsc_llr_into(&rx_bsc, p as f32, &mut bsc_llrs);
    let dec_bsc = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        25,
    )
    .unwrap();
    let mut ws_bsc = dec_bsc.workspace().unwrap();
    let mut decoded_bsc = vec![0u8; cw.len()];
    let out_bsc = dec_bsc
        .decode_bits_into(&bsc_llrs, &mut decoded_bsc, &mut ws_bsc)
        .unwrap();
    assert!(out_bsc.is_verified());
    assert_eq!(decoded_bsc, cw);
}

#[test]
fn wifi_bec_and_pattern_erasure_recovery() {
    let wifi = wifi_802_11n_rate_half();
    let enc = BinaryEncoder::new(&wifi).unwrap();
    let mut enc_ws = enc.workspace().unwrap();
    let msg = seeded_bits(wifi.dimension(), 0x5749_4649_4245_4331);
    let mut cw_bits = vec![0u8; wifi.length()];
    enc.encode_bits_into(&msg, &mut cw_bits, &mut enc_ws)
        .unwrap();
    let mut cw_elems = vec![Elem::<Gf1>::ZERO; wifi.length()];
    bits_to_word_into(&cw_bits, &mut cw_elems).unwrap();

    // 1. Memoryless BEC over random erasure pattern.
    let mut bec = Bec::new(Seed::new(0x5749_4649_4245_4332).stream(0), 0.15).unwrap();
    let mut bec_rx = vec![None; cw_bits.len()];
    let erased_count = bec
        .apply_into(Bits::unpacked(&cw_bits), &mut bec_rx)
        .unwrap();
    assert!(erased_count > 0);

    let erased_coords: Vec<usize> = bec_rx
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.is_none().then_some(i))
        .collect();
    let mut er_in = cw_elems.clone();
    for &idx in &erased_coords {
        er_in[idx] = Elem::<Gf1>::ZERO;
    }

    let er_dec = BinaryErasureDecoder::new(wifi.inner());
    let mut er_ws = er_dec.workspace().unwrap();
    let mut er_out = vec![Elem::<Gf1>::ZERO; cw_elems.len()];
    let rep = er_dec
        .recover_into(&er_in, &erased_coords, &mut er_out, &mut er_ws)
        .unwrap();
    assert_eq!(rep.erased_count, erased_count);
    assert_eq!(er_out, cw_elems);

    // Same BEC realization decoded via BEC ±INFINITY / 0 LLRs.
    let mut bec_llrs = vec![0.0f32; cw_bits.len()];
    bec_llr_into(&bec_rx, &mut bec_llrs);
    let sp_dec = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        25,
    )
    .unwrap();
    let mut sp_ws = sp_dec.workspace().unwrap();
    let mut decoded_bits = vec![0u8; cw_bits.len()];
    let out = sp_dec
        .decode_bits_into(&bec_llrs, &mut decoded_bits, &mut sp_ws)
        .unwrap();
    assert!(out.is_verified());
    assert_eq!(decoded_bits, cw_bits);

    // 2. Exact-weight parity erasure pattern via PatternSampler + BinaryRecoveryPlan.
    let info_set = wifi.default_information_set();
    let parity: Vec<usize> = (0..wifi.length())
        .filter(|coord| info_set.binary_search(coord).is_err())
        .collect();
    let chosen =
        PatternSampler::new(Seed::new(0x5749_4649_5041_5430).stream(0)).support(parity.len(), 162);
    let mut pattern_erased: Vec<usize> = chosen.into_iter().map(|i| parity[i]).collect();
    pattern_erased.sort_unstable();

    let mut pat_in = cw_elems.clone();
    for &idx in &pattern_erased {
        pat_in[idx] = Elem::<Gf1>::ZERO;
    }
    let plan = BinaryRecoveryPlan::new(wifi.inner(), &pattern_erased).unwrap();
    let mut plan_ws = plan.workspace().unwrap();
    let mut pat_out = vec![Elem::<Gf1>::ZERO; cw_elems.len()];
    let pat_rep = plan
        .recover_into(&pat_in, &mut pat_out, &mut plan_ws)
        .unwrap();
    assert_eq!(pat_rep.erased_count, 162);
    assert_eq!(pat_out, cw_elems);
}

#[test]
fn wifi_ir_harq_over_biawgn() {
    let wifi = wifi_802_11n_rate_half();
    let info_set: Vec<usize> = (0..wifi.dimension()).collect();
    let enc = BinaryEncoder::systematic(&wifi, &info_set).unwrap();
    let mut enc_ws = enc.workspace().unwrap();

    let mut msg_bits = seeded_bits(wifi.dimension(), 0x4841_5251_4D53_4731);
    for slot in &mut msg_bits[..16] {
        *slot = 0;
    }
    let mut cw_bits = vec![0u8; wifi.length()];
    enc.encode_bits_into(&msg_bits, &mut cw_bits, &mut enc_ws)
        .unwrap();
    let mut cw_elems = vec![Elem::<Gf1>::ZERO; wifi.length()];
    bits_to_word_into(&cw_bits, &mut cw_elems).unwrap();

    let shortened: Vec<u32> = (0..16).collect();
    let shortening = Shortening::new(wifi.length(), &shortened).unwrap();
    let plan1 = RatePlan::new(
        RateSchedule::circular(wifi.length(), 16, 480, &shortened).unwrap(),
        Shortening::new(wifi.length(), &shortened).unwrap(),
    )
    .unwrap();
    let plan2 = RatePlan::new(
        RateSchedule::circular(wifi.length(), 496, 300, &shortened).unwrap(),
        Shortening::new(wifi.length(), &shortened).unwrap(),
    )
    .unwrap();

    let mut tx1 = vec![0u8; plan1.tx_len()];
    let mut tx2 = vec![0u8; plan2.tx_len()];
    transmit_bits_into(&plan1, &cw_bits, &mut tx1).unwrap();
    transmit_bits_into(&plan2, &cw_bits, &mut tx2).unwrap();

    let master = Seed::new(0x4841_5251_4157_474E);
    let mut ch1 = BiAwgn::new(master.frame(FrameAddress { link: 0, frame: 0 }), 0.85).unwrap();
    let y1 = ch1.apply(Bits::unpacked(&tx1)).unwrap();
    let mut rx1 = vec![0.0f32; tx1.len()];
    awgn_llr_into(&y1, ch1.variance(), &mut rx1);
    assert!(
        rx1.iter()
            .zip(&tx1)
            .any(|(&llr, &bit)| u8::from(llr < 0.0) != bit),
        "round 1 BI-AWGN must flip bits"
    );

    let mut ch2 = BiAwgn::new(master.frame(FrameAddress { link: 0, frame: 1 }), 0.70).unwrap();
    let y2 = ch2.apply(Bits::unpacked(&tx2)).unwrap();
    let mut rx2 = vec![0.0f32; tx2.len()];
    awgn_llr_into(&y2, ch2.variance(), &mut rx2);

    let mut harq = BinaryHarq::<f32>::new(shortening).unwrap();
    harq.combine(plan1.schedule(), &rx1).unwrap();
    harq.combine(plan2.schedule(), &rx2).unwrap();
    assert_eq!(harq.rounds(), 2);

    let dec = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        25,
    )
    .unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut decoded = vec![Elem::<Gf1>::ZERO; wifi.length()];
    let out = dec
        .decode_soft_into(harq.channel(), &mut decoded, &mut ws)
        .unwrap();
    assert!(out.is_verified());
    assert_eq!(decoded, cw_elems);

    let mut extracted = vec![Elem::<Gf1>::ZERO; wifi.dimension()];
    enc.extract_into(&decoded, &mut extracted);
    let mut rec_msg = vec![0u8; wifi.dimension()];
    word_to_bits_into(&extracted, &mut rec_msg);
    assert_eq!(rec_msg, msg_bits);
}

#[test]
fn sc_window_and_gldpc_over_biawgn() {
    // 1. Terminated SC-LDPC sliding-window decoding over BI-AWGN.
    let b0 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 0), (0, 1, 0), (0, 2, 0)]).unwrap();
    let b1 = Protograph::<()>::from_entries(1, 3, &[(0, 0, 1), (0, 1, 3)]).unwrap();
    let sc = SpatialCode::couple_binary(&[b0, b1], 8, 8, CouplingBoundary::Terminated).unwrap();
    let sc_cert = sc.certify().unwrap();
    let sc_enc = BinaryEncoder::new(&sc_cert).unwrap();
    let mut sc_enc_ws = sc_enc.workspace().unwrap();
    let sc_msg = seeded_bits(sc_cert.dimension(), 0x5343_574E_4348_0001);
    let mut sc_cw = vec![0u8; sc_cert.length()];
    sc_enc
        .encode_bits_into(&sc_msg, &mut sc_cw, &mut sc_enc_ws)
        .unwrap();

    let sc_llrs = noisy_bpsk_llrs(&sc_cw, 0.55, 0x5343_574E_4348_0002);
    let plan = BinaryWindowPlan::new(&sc, 4).unwrap();
    let sc_dec = BinaryWindowDecoder::<f32>::new(
        &sc,
        &plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        12,
    )
    .unwrap();
    let mut sc_ws = sc_dec.workspace().unwrap();
    let mut sc_out = vec![0u8; sc_cert.length()];
    let sc_res = sc_dec
        .decode_bits_into(&sc_llrs, &mut sc_out, &mut sc_ws)
        .unwrap();
    assert!(sc_res.is_verified());
    assert_eq!(sc_out, sc_cw);

    // 2. GLDPC (Hamming [7, 4]) expanded and component-MAP decoding over BI-AWGN.
    let hamming = LocalCode::hamming(3).unwrap();
    let graph = TannerGraph::from_csr(
        13,
        &[0, 7, 14],
        &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
    )
    .unwrap();
    let gldpc = GeneralizedCode::homogeneous(graph, hamming).unwrap();
    let g_cert = gldpc.certify().unwrap();
    let g_enc = BinaryEncoder::new(&g_cert).unwrap();
    let mut g_enc_ws = g_enc.workspace().unwrap();
    let g_msg = seeded_bits(g_cert.dimension(), 0x474C_4450_4348_0001);
    let mut g_cw = vec![0u8; g_cert.length()];
    g_enc
        .encode_bits_into(&g_msg, &mut g_cw, &mut g_enc_ws)
        .unwrap();

    let g_llrs = noisy_bpsk_llrs(&g_cw, 0.50, 0x474C_4450_4348_0002);
    let exp_dec = gldpc
        .expanded_decoder::<f32>(SingleParity::sum_product(), Schedule::Layered, 12)
        .unwrap();
    let mut exp_ws = exp_dec.workspace().unwrap();
    let mut exp_out = vec![0u8; g_cert.length()];
    let exp_res = exp_dec
        .decode_bits_into(&g_llrs, &mut exp_out, &mut exp_ws)
        .unwrap();
    assert!(exp_res.is_verified());
    assert_eq!(exp_out, g_cw);

    #[cfg(feature = "std")]
    {
        let comp_dec: ComponentDecoder<'_, f32> = gldpc
            .component_decoder::<f32>(1.0, Schedule::Flooding, 6)
            .unwrap();
        let mut comp_ws = comp_dec.workspace().unwrap();
        let mut comp_out = vec![0u8; g_cert.length()];
        let comp_res = comp_dec
            .decode_bits_into(&g_llrs, &mut comp_out, &mut comp_ws)
            .unwrap();
        assert!(comp_res.is_verified());
        assert_eq!(comp_out, g_cw);
    }
}

#[test]
fn qary_gf16_and_m31_over_wchannel() {
    // 1. GF(16) PEG encode, BI-AWGN soft decode, and SymbolChannel q-ary erasure recovery.
    let gf16_n = 64usize;
    let gf16_deg = vec![3usize; gf16_n];
    let gf16_code = peg_weighted::<Gf16>(32, &gf16_deg, 0x4746_3136_4348).unwrap();
    let gf16_cert = gf16_code.certify().unwrap();
    let gf16_enc = WeightedEncoder::new(&gf16_cert).unwrap();
    let mut gf16_enc_ws = gf16_enc.workspace().unwrap();

    let mut sym_rng = Seed::new(0x4746_3136_5359_4D31)
        .stream(0)
        .rng(Domain::SymbolReplacement);
    let gf16_msg: Vec<Elem<Gf16>> = (0..gf16_cert.dimension())
        .map(|_| Elem::<Gf16>::from_index(u128::from(sym_rng.next_u64() & 0xF)).unwrap())
        .collect();
    let mut gf16_cw = vec![Elem::<Gf16>::ZERO; gf16_n];
    gf16_enc
        .encode_into(&gf16_msg, &mut gf16_cw, &mut gf16_enc_ws)
        .unwrap();
    assert!(gf16_cert.contains(&gf16_cw, &mut ()).unwrap());

    let mut cw_bits = Vec::with_capacity(gf16_n * 4);
    for &sym in &gf16_cw {
        let raw = usize::try_from(sym.to_index()).unwrap();
        for b in 0..4 {
            cw_bits.push(u8::from((raw >> b) & 1 != 0));
        }
    }
    let bit_llrs = noisy_bpsk_llrs(&cw_bits, 0.55, 0x4746_3136_4249_4131);
    let order = Gf16::ORDER as usize;
    let mut raw_ll = vec![0.0f32; gf16_n * order];
    for var in 0..gf16_n {
        let var_bits = &bit_llrs[var * 4..(var + 1) * 4];
        let row = &mut raw_ll[var * order..(var + 1) * order];
        for (sym, slot) in row.iter_mut().enumerate() {
            *slot = var_bits
                .iter()
                .enumerate()
                .filter(|&(b, _)| (sym >> b) & 1 != 0)
                .map(|(_, &llr)| -llr)
                .sum();
        }
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).unwrap();
    let gf16_dec =
        QaryDecoder::<Gf16>::new(&gf16_code, Algorithm::SumProduct, Schedule::Layered, 12).unwrap();
    let mut gf16_dec_ws = gf16_dec.workspace().unwrap();
    let mut gf16_out = vec![Elem::<Gf16>::ZERO; gf16_n];
    let bp_res = gf16_dec
        .decode_soft_into(slab.as_view(), &mut gf16_out, &mut gf16_dec_ws)
        .unwrap();
    assert!(bp_res.is_verified());
    assert_eq!(gf16_out, gf16_cw);

    // Fixed-weight SymbolChannel erasures over GF(16) parity coordinates.
    let gf16_info = gf16_cert.default_information_set();
    let gf16_parity: Vec<usize> = (0..gf16_n)
        .filter(|coord| gf16_info.binary_search(coord).is_err())
        .collect();
    let mut gf16_parity_u8: Vec<u8> = gf16_parity
        .iter()
        .map(|&coord| u8::try_from(gf16_cw[coord].to_index()).unwrap())
        .collect();
    let mut gf16_flags = vec![false; gf16_parity.len()];
    let mut gf16_scratch = vec![0usize; gf16_parity.len()];
    let mut gf16_qch =
        SymbolChannel::qec(Seed::new(0x4746_3136_5145_4331).stream(0), 16, 0.2).unwrap();
    let q_counts = gf16_qch
        .fixed_weight_in_place(
            &mut gf16_parity_u8,
            0,
            gf16_parity.len().min(16),
            &mut gf16_flags,
            &mut gf16_scratch,
        )
        .unwrap();
    assert_eq!(q_counts.errors, 0);
    let gf16_erased: Vec<usize> = gf16_parity
        .iter()
        .zip(&gf16_flags)
        .filter_map(|(&coord, &is_er)| is_er.then_some(coord))
        .collect();
    let mut gf16_er_in = gf16_cw.clone();
    for &coord in &gf16_erased {
        gf16_er_in[coord] = Elem::<Gf16>::ZERO;
    }
    let gf16_edec = WeightedErasureDecoder::new(&gf16_code);
    let mut gf16_ews = gf16_edec.workspace().unwrap();
    let mut gf16_er_out = vec![Elem::<Gf16>::ZERO; gf16_n];
    gf16_edec
        .recover_into(&gf16_er_in, &gf16_erased, &mut gf16_er_out, &mut gf16_ews)
        .unwrap();
    assert_eq!(gf16_er_out, gf16_cw);

    // 2. Mersenne31 PEG erasure recovery driven by SymbolChannel::fixed_weight_in_place.
    let m31_n = 128usize;
    let m31_deg = vec![3usize; m31_n];
    let m31_code = peg_weighted::<Mersenne31>(64, &m31_deg, 0x4D31_4348_0001).unwrap();
    let m31_cert = m31_code.certify().unwrap();
    let m31_enc = WeightedEncoder::new(&m31_cert).unwrap();
    let mut m31_enc_ws = m31_enc.workspace().unwrap();
    let m31_msg: Vec<Elem<Mersenne31>> = (0..m31_cert.dimension())
        .map(|i| Elem::<Mersenne31>::from_raw(u32::try_from(i).unwrap() * 17 + 3))
        .collect();
    let mut m31_cw = vec![Elem::<Mersenne31>::ZERO; m31_n];
    m31_enc
        .encode_into(&m31_msg, &mut m31_cw, &mut m31_enc_ws)
        .unwrap();

    let m31_info = m31_cert.default_information_set();
    let m31_parity: Vec<usize> = (0..m31_n)
        .filter(|coord| m31_info.binary_search(coord).is_err())
        .collect();
    let mut m31_parity_u32: Vec<u32> = m31_parity
        .iter()
        .map(|&coord| u32::try_from(m31_cw[coord].to_index()).unwrap())
        .collect();
    let mut m31_flags = vec![false; m31_parity.len()];
    let mut m31_scratch = vec![0usize; m31_parity.len()];
    let mut m31_qch = SymbolChannel::qec(
        Seed::new(0x4D31_5145_4331).stream(0),
        Mersenne31::ORDER,
        0.25,
    )
    .unwrap();
    let er_target = m31_cert.rank().min(48).min(m31_parity.len());
    let m31_counts = m31_qch
        .fixed_weight_in_place(
            &mut m31_parity_u32,
            0,
            er_target,
            &mut m31_flags,
            &mut m31_scratch,
        )
        .unwrap();
    assert_eq!(m31_counts.erasures, er_target);

    let m31_erased: Vec<usize> = m31_parity
        .iter()
        .zip(&m31_flags)
        .filter_map(|(&coord, &is_er)| is_er.then_some(coord))
        .collect();
    let mut m31_rx = m31_cw.clone();
    for &coord in &m31_erased {
        m31_rx[coord] = Elem::<Mersenne31>::ZERO;
    }
    let m31_plan = WeightedRecoveryPlan::new(&m31_code, &m31_erased).unwrap();
    let mut m31_ws = m31_plan.workspace().unwrap();
    let mut m31_rec = vec![Elem::<Mersenne31>::ZERO; m31_n];
    let m31_rep = m31_plan
        .recover_into(&m31_rx, &mut m31_rec, &mut m31_ws)
        .unwrap();
    assert_eq!(m31_rep.erased_count, er_target);
    assert_eq!(m31_rec, m31_cw);
}
