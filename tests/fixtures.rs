//! Frozen deterministic `X7` wire/topology/codec fixtures across SIMD tiers.

use bp_engine::Schedule;
use bp_engine::binary::{OMS_BETA_I8, SingleParity};
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FieldElem, FiniteField};
use fgraph::weight::Weighted;
use ldpc::code::{BinaryCode, WeightedCode, bits_to_word_into};
use ldpc::construction::{
    CouplingBoundary, Protograph, SpatialCode, peg_binary, peg_weighted, wifi_802_11n_rate_half,
};
use ldpc::decode::BinaryDecoder;
use ldpc::encode::BinaryEncoder;
use linear_code::code::{Code, Dimension, Gf1, Membership, Syndrome};
use softmetric::channel::awgn_llr_into;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::Seed;

type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

fn fnv1a_bytes(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv1a_usize(hash: &mut u64, value: usize) {
    let v = u64::try_from(value).expect("usize fits u64");
    fnv1a_bytes(hash, &v.to_le_bytes());
}

fn fnv1a_u32(hash: &mut u64, value: u32) {
    fnv1a_bytes(hash, &value.to_le_bytes());
}

fn hash_binary_code(code: &BinaryCode) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv1a_usize(&mut hash, code.variable_count());
    fnv1a_usize(&mut hash, code.logical_check_count());
    fnv1a_usize(&mut hash, code.active_check_count());
    fnv1a_usize(&mut hash, code.edge_count());
    if let Some(map) = code.active_to_logical() {
        fnv1a_usize(&mut hash, map.len());
        for &row in map {
            fnv1a_u32(&mut hash, row);
        }
    } else {
        fnv1a_usize(&mut hash, 0);
    }
    let graph = code.graph();
    for active in 0..code.active_check_count() {
        let neighbors = graph
            .check_neighbors(u32::try_from(active).expect("active fits u32"))
            .expect("active check in range");
        fnv1a_usize(&mut hash, neighbors.len());
        for &var in neighbors {
            fnv1a_u32(&mut hash, var);
        }
    }
    hash
}

fn hash_weighted_code<F: Field>(code: &WeightedCode<F>) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv1a_usize(&mut hash, code.variable_count());
    fnv1a_usize(&mut hash, code.logical_check_count());
    fnv1a_usize(&mut hash, code.active_check_count());
    fnv1a_usize(&mut hash, code.edge_count());
    if let Some(map) = code.active_to_logical() {
        fnv1a_usize(&mut hash, map.len());
        for &row in map {
            fnv1a_u32(&mut hash, row);
        }
    } else {
        fnv1a_usize(&mut hash, 0);
    }
    let graph = code.graph();
    let topo = graph.topology();
    for active in 0..code.active_check_count() {
        let chk = u32::try_from(active).expect("active fits u32");
        let neighbors = topo.check_neighbors(chk).expect("active check in range");
        let weights = graph.check_weights(chk).expect("active check in range");
        fnv1a_usize(&mut hash, neighbors.len());
        for (&var, &w) in neighbors.iter().zip(weights) {
            fnv1a_u32(&mut hash, var);
            fnv1a_bytes(&mut hash, &w.get().to_index().to_le_bytes());
        }
    }
    hash
}

fn hash_bits(bits: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv1a_usize(&mut hash, bits.len());
    fnv1a_bytes(&mut hash, bits);
    hash
}

fn hash_usize_slice(values: &[usize]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv1a_usize(&mut hash, values.len());
    for &v in values {
        fnv1a_usize(&mut hash, v);
    }
    hash
}

#[test]
fn qc_protograph_lifting_fixtures_are_frozen() {
    let bin_proto = Protograph::<()>::from_entries(
        3,
        4,
        &[
            (0, 0, 1),
            (0, 0, 1),
            (1, 1, 3),
            (1, 3, 2),
            (2, 0, 0),
            (2, 0, 0),
            (2, 0, 2),
        ],
    )
    .unwrap();
    let bin_code = bin_proto.lift_binary(4).unwrap();
    assert_eq!(bin_code.variable_count(), 16);
    assert_eq!(bin_code.logical_check_count(), 12);
    assert_eq!(bin_code.active_check_count(), 8);
    assert_eq!(
        bin_code.active_to_logical(),
        Some(&[4u32, 5, 6, 7, 8, 9, 10, 11][..])
    );
    assert_eq!(hash_binary_code(&bin_code), 0x5dec_2596_c578_0c35);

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
    assert_eq!(hash_weighted_code(&code256), 0xa7e5_1d62_3d8a_ae81);
    let cert256 = code256.certify().unwrap();
    assert_eq!(cert256.rank(), 3);
    assert_eq!(cert256.dimension(), 3);

    let wa = Weighted::new(Elem::<Mersenne31>::from_raw(5)).unwrap();
    let wneg = Weighted::new(Elem::<Mersenne31>::from_raw(5).neg()).unwrap();
    let wb = Weighted::new(Elem::<Mersenne31>::from_raw(7)).unwrap();
    let proto_m31 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(
        2,
        2,
        &[
            (0, 1, 0, wa),
            (0, 1, 0, wneg),
            (1, 0, 1, wa),
            (1, 0, 1, wa),
            (1, 1, 2, wb),
        ],
    )
    .unwrap();
    let code_m31 = proto_m31.lift_weighted(3).unwrap();
    assert_eq!(code_m31.logical_check_count(), 6);
    assert_eq!(code_m31.active_check_count(), 3);
    assert_eq!(code_m31.active_to_logical(), Some(&[3u32, 4, 5][..]));
    assert_eq!(hash_weighted_code(&code_m31), 0xada0_dade_2e28_ec1f);
    let cert_m31 = code_m31.certify().unwrap();
    assert_eq!(cert_m31.rank(), 3);
    assert_eq!(cert_m31.dimension(), 3);
}

#[test]
fn spatial_coupling_unrolling_fixtures_are_frozen() {
    let b0 = Protograph::<()>::from_entries(2, 3, &[(0, 0, 0), (0, 1, 2), (1, 2, 1)]).unwrap();
    let b1 = Protograph::<()>::from_entries(2, 3, &[(0, 0, 1), (1, 1, 0)]).unwrap();
    let sc_term =
        SpatialCode::couple_binary(&[b0, b1], 4, 3, CouplingBoundary::Terminated).unwrap();
    assert_eq!(sc_term.length(), 36);
    assert_eq!(sc_term.check_count(), 30);
    assert_eq!(sc_term.section_active_check_range(0), Some(0..6));
    assert_eq!(sc_term.section_active_check_range(1), Some(6..12));
    assert_eq!(sc_term.section_active_check_range(2), Some(12..18));
    assert_eq!(sc_term.section_active_check_range(3), Some(18..24));
    assert_eq!(sc_term.section_active_check_range(4), Some(24..30));
    assert_eq!(hash_binary_code(sc_term.inner()), 0x1250_8c25_612a_8033);

    // Tail-biting with L = 2 <= mu = 2: B0 and B2 cancel across wrap-around.
    let tb0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
    let tb1 = Protograph::<()>::from_entries(1, 2, &[(0, 1, 2)]).unwrap();
    let tb2 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
    let sc_tb =
        SpatialCode::couple_binary(&[tb0, tb1, tb2], 2, 3, CouplingBoundary::TailBiting).unwrap();
    assert_eq!(sc_tb.section_active_check_range(0), Some(0..3));
    assert_eq!(sc_tb.section_active_check_range(1), Some(3..6));
    assert_eq!(hash_binary_code(sc_tb.inner()), 0xa208_24f4_b161_0e95);

    // Odd-characteristic tail-biting L = 2 <= mu = 2 over Mersenne31.
    let wa = Weighted::new(Elem::<Mersenne31>::from_raw(5)).unwrap();
    let wb = Weighted::new(Elem::<Mersenne31>::from_raw(7)).unwrap();
    let wneg = Weighted::new(Elem::<Mersenne31>::from_raw(5).neg()).unwrap();
    let mb0 =
        Protograph::<Weighted<Mersenne31>>::from_weighted_entries(1, 1, &[(0, 0, 1, wa)]).unwrap();
    let mb1 =
        Protograph::<Weighted<Mersenne31>>::from_weighted_entries(1, 1, &[(0, 0, 0, wb)]).unwrap();
    let mb2 = Protograph::<Weighted<Mersenne31>>::from_weighted_entries(1, 1, &[(0, 0, 1, wneg)])
        .unwrap();
    let sc_tb_m31 =
        SpatialCode::couple_weighted(&[mb0, mb1, mb2], 2, 2, CouplingBoundary::TailBiting).unwrap();
    assert_eq!(sc_tb_m31.section_active_check_range(0), Some(0..2));
    assert_eq!(sc_tb_m31.section_active_check_range(1), Some(2..4));
    assert_eq!(hash_weighted_code(sc_tb_m31.inner()), 0x79b5_0e7f_67eb_9dc5);
    let cert_tb = sc_tb_m31.certify().unwrap();
    assert_eq!(cert_tb.rank(), 4);
    assert_eq!(cert_tb.dimension(), 0);
}

#[test]
fn peg_topology_and_weight_fixtures_are_frozen() {
    let degrees = [3usize, 3, 2, 3, 2, 3];
    let seed = 0xDEAD_BEEF_CAFE_BABEu64;
    let bin = peg_binary(10, &degrees, seed).unwrap();
    let w256 = peg_weighted::<Gf256>(10, &degrees, seed).unwrap();
    let wm31 = peg_weighted::<Mersenne31>(10, &degrees, seed).unwrap();

    assert_eq!(bin.graph(), w256.graph().topology());
    assert_eq!(w256.graph().topology(), wm31.graph().topology());
    assert!(bin.active_to_logical().is_none());

    let expected_rows: [&[u32]; 10] = [
        &[1],
        &[2],
        &[3],
        &[1, 3],
        &[0, 5],
        &[3, 5],
        &[0, 4],
        &[2, 5],
        &[0],
        &[1, 4],
    ];
    for (chk, expected) in expected_rows.iter().enumerate() {
        assert_eq!(
            bin.graph().check_neighbors(u32::try_from(chk).unwrap()),
            Some(*expected)
        );
    }
    assert_eq!(
        w256.graph().check_weights(0).unwrap()[0].get(),
        Elem::<Gf256>::from_raw(151)
    );
    assert_eq!(
        wm31.graph().check_weights(0).unwrap()[0].get(),
        Elem::<Mersenne31>::from_raw(1_422_793_367)
    );
    assert_eq!(hash_binary_code(&bin), 0xcd0f_620e_e3cc_5394);
    assert_eq!(hash_weighted_code(&w256), 0x260c_a8f2_ab55_7883);
    assert_eq!(hash_weighted_code(&wm31), 0xe2ed_6184_8d09_2639);

    let peg_singleton = peg_binary(4, &[1, 1, 1, 2], 42).unwrap();
    let expected_singleton: [&[u32]; 4] = [&[0], &[2], &[1, 3], &[3]];
    for (chk, expected) in expected_singleton.iter().enumerate() {
        assert_eq!(
            peg_singleton
                .graph()
                .check_neighbors(u32::try_from(chk).unwrap()),
            Some(*expected)
        );
    }
    assert_eq!(hash_binary_code(&peg_singleton), 0x2216_c9e8_9423_aa24);

    let peg_sparse = peg_binary(6, &[1, 1], 123).unwrap();
    assert_eq!(peg_sparse.logical_check_count(), 6);
    assert_eq!(peg_sparse.active_check_count(), 2);
    assert_eq!(peg_sparse.active_to_logical(), Some(&[4u32, 5][..]));
    assert_eq!(peg_sparse.graph().check_neighbors(0), Some(&[0u32][..]));
    assert_eq!(peg_sparse.graph().check_neighbors(1), Some(&[1u32][..]));
    assert_eq!(hash_binary_code(&peg_sparse), 0xc2a8_bf10_35d5_0813);
}

#[test]
fn wifi_802_11n_rate_half_frozen_round_trip() {
    let cert = wifi_802_11n_rate_half();
    assert_eq!(cert.length(), 648);
    assert_eq!(cert.rank(), 324);
    assert_eq!(cert.dimension(), 324);

    let def_info = cert.default_information_set();
    assert_eq!(
        &def_info[..10],
        &[134, 242, 296, 323, 325, 326, 327, 328, 329, 330]
    );
    assert_eq!(hash_usize_slice(def_info), 0x1d41_3cca_13e9_fe6d);

    let msg_bits: Vec<u8> = (0usize..324)
        .map(|j| u8::from((j * 7 + 3).is_multiple_of(5)))
        .collect();
    let mut msg_elems = vec![Elem::<Gf1>::ZERO; 324];
    bits_to_word_into(&msg_bits, &mut msg_elems).unwrap();

    // Default certified information set encoding.
    let enc_def = BinaryEncoder::new(&cert).unwrap();
    let mut ws_def = enc_def.workspace().unwrap();
    let mut cw_def = vec![0u8; 648];
    enc_def
        .encode_bits_into(&msg_bits, &mut cw_def, &mut ws_def)
        .unwrap();
    assert_eq!(hash_bits(&cw_def), 0x8252_cde3_9793_aa38);
    assert!(cert.inner().is_codeword_hard(&cw_def).unwrap());
    let mut cw_def_elems = vec![Elem::<Gf1>::ZERO; 648];
    bits_to_word_into(&cw_def, &mut cw_def_elems).unwrap();
    assert!(cert.contains(&cw_def_elems, &mut ()).unwrap());
    let mut extracted = vec![Elem::<Gf1>::ZERO; 324];
    enc_def.extract_into(&cw_def_elems, &mut extracted);
    assert_eq!(extracted, msg_elems);

    // Normative systematic encoding over 0..324.
    let sys_info: Vec<usize> = (0..324).collect();
    let enc_sys = BinaryEncoder::systematic(&cert, &sys_info).unwrap();
    let mut ws_sys = enc_sys.workspace().unwrap();
    let mut cw_sys = vec![0u8; 648];
    enc_sys
        .encode_bits_into(&msg_bits, &mut cw_sys, &mut ws_sys)
        .unwrap();
    assert_eq!(&cw_sys[..324], msg_bits.as_slice());
    assert_eq!(hash_bits(&cw_sys), 0xa840_9a13_d530_9255);
    let mut cw_sys_elems = vec![Elem::<Gf1>::ZERO; 648];
    bits_to_word_into(&cw_sys, &mut cw_sys_elems).unwrap();
    let mut syn = vec![Elem::<Gf1>::ONE; 324];
    cert.syndrome_into(&cw_sys_elems, &mut syn, &mut ())
        .unwrap();
    assert_eq!(syn, vec![Elem::<Gf1>::ZERO; 324]);

    // Noiseless and noisy BP recovery (SPA f32 + OMS i8).
    let dec_f32 = BinaryDecoder::<f32>::new(
        cert.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        20,
    )
    .unwrap();
    let mut dec_ws_f32 = dec_f32.workspace().unwrap();

    let clean_f32: Vec<f32> = cw_sys
        .iter()
        .map(|&b| if b == 0 { 4.0 } else { -4.0 })
        .collect();
    let mut rec_clean = vec![0u8; 648];
    let out_clean = dec_f32
        .decode_bits_into(&clean_f32, &mut rec_clean, &mut dec_ws_f32)
        .unwrap();
    assert!(out_clean.is_verified());
    assert_eq!(rec_clean, cw_sys);

    let mut ch = BiAwgn::new(Seed::new(0x5749_4649_4649_5831).stream(0), 0.70).unwrap();
    let rx_samples = ch.apply(Bits::unpacked(&cw_sys)).unwrap();
    let mut noisy_f32 = vec![0.0f32; 648];
    awgn_llr_into(&rx_samples, ch.variance(), &mut noisy_f32);
    let bit_errors_f32 = noisy_f32
        .iter()
        .zip(&cw_sys)
        .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
        .count();
    assert!(bit_errors_f32 > 0, "BI-AWGN fixture must flip bits");
    let mut rec_noisy = vec![0u8; 648];
    let out_noisy = dec_f32
        .decode_bits_into(&noisy_f32, &mut rec_noisy, &mut dec_ws_f32)
        .unwrap();
    assert!(out_noisy.is_verified());
    assert_eq!(rec_noisy, cw_sys);

    let dec_i8 = BinaryDecoder::<i8>::new(
        cert.inner(),
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Layered,
        20,
    )
    .unwrap();
    let mut dec_ws_i8 = dec_i8.workspace().unwrap();
    let q8 = UniformQuantizer::<i8>::new(4.0);
    let mut noisy_i8 = vec![0i8; 648];
    q8.quantize_into(&noisy_f32, &mut noisy_i8);
    let mut rec_i8 = vec![0u8; 648];
    let out_i8 = dec_i8
        .decode_bits_into(&noisy_i8, &mut rec_i8, &mut dec_ws_i8)
        .unwrap();
    assert!(out_i8.is_verified());
    assert_eq!(rec_i8, cw_sys);
}
