//! Criterion competitor comparison and public-API self-baseline suite for `ldpc`.

use core::num::NonZeroU32;
use std::hint::black_box;
use std::time::Duration;

use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldElem};
use fgraph::topology::TannerGraph;
use ldpc::code::WeightedCode;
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
use ldpc_compare::{
    Aff3ctBridge, Gf16, Gf256Rs, WIFI_I8_SCALE, WIFI_INFO, WIFI_MAX_ITE, WIFI_OMS_BETA, WIFI_VARS,
    WIFI_Z, build_labsticc_code, build_ldpc_toolbox_matrix, deterministic_bits_u8,
    make_labsticc_frame, make_wifi_frames, noisy_bpsk_llrs, noisy_gf16_slab,
    sample_parity_erasures, verify_all,
};
use ldpc_toolbox::decoder::arithmetic::Tanhf32;
use ldpc_toolbox::decoder::{flooding, horizontal_layered};
use ldpc_toolbox::encoder::Encoder as ToolboxEncoder;
use ldpc_toolbox::gf2::GF2;
use linear_code::code::{Code, Dimension, Gf1};
use ndarray::Array1;
use num_traits::{One, Zero};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use rayon::ThreadPoolBuilder;
use syndrome::qc_ldpc::QcLdpcDecoder;
use syndrome::quantize::QuantParams;
use syndrome::wifi_ldpc_tables::{wifi_ldpc_decoder, wifi_ldpc_encoder};

const FRAME_COUNT: usize = 4;
const BATCH_FRAMES: usize = 64;
const BATCH_ITERS: u32 = 10;

fn bench_wifi_encode(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let sys_info: Vec<usize> = (0..WIFI_INFO).collect();
    let enc_def = BinaryEncoder::new(&wifi).unwrap();
    let enc_sys = BinaryEncoder::systematic(&wifi, &sys_info).unwrap();
    let mut ws_def = enc_def.workspace().unwrap();
    let mut ws_sys = enc_sys.workspace().unwrap();

    let msg_bits = deterministic_bits_u8(WIFI_INFO, 0x454E_4331_0001);
    let mut cw_bits = vec![0u8; WIFI_VARS];

    let syn_enc = wifi_ldpc_encoder(WIFI_Z, 1, 2).unwrap();
    let mut cw_syn = vec![0u8; WIFI_VARS];

    let ltb_h = build_ldpc_toolbox_matrix(wifi.inner());
    let ltb_enc = ToolboxEncoder::from_h(&ltb_h).unwrap();
    let ltb_msg = Array1::from_vec(
        msg_bits
            .iter()
            .map(|&b| if b == 0 { GF2::zero() } else { GF2::one() })
            .collect(),
    );

    let mut group = c.benchmark_group("wifi648_encode");
    group.throughput(Throughput::Elements(WIFI_VARS as u64));
    group.bench_function("ldpc_default_bits", |b| {
        b.iter(|| {
            enc_def
                .encode_bits_into(black_box(&msg_bits), black_box(&mut cw_bits), &mut ws_def)
                .unwrap();
        });
    });
    group.bench_function("ldpc_systematic_bits", |b| {
        b.iter(|| {
            enc_sys
                .encode_bits_into(black_box(&msg_bits), black_box(&mut cw_bits), &mut ws_sys)
                .unwrap();
        });
    });
    group.bench_function("syndrome_qc", |b| {
        b.iter(|| {
            syn_enc
                .encode(black_box(&msg_bits), black_box(&mut cw_syn))
                .unwrap();
        });
    });
    group.bench_function("ldpc_toolbox", |b| {
        b.iter(|| black_box(ltb_enc.encode(black_box(&ltb_msg))));
    });
    group.finish();
}

fn bench_wifi_oms_i8_layered(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let graph = wifi.inner().graph();
    let frames = make_wifi_frames(&wifi, FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_oms_i8_layered");
    group.throughput(Throughput::Elements(edges));

    let mut dec_ldpc = BinaryDecoder::<i8>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        max_ite,
    )
    .unwrap();
    dec_ldpc.set_early_termination(true);
    dec_ldpc.set_syndrome_cadence(cadence1);
    let mut ws_ldpc = dec_ldpc.workspace().unwrap();
    let mut out_ldpc = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("ldpc", |b| {
        b.iter(|| {
            let ch = &frames.ldpc_i8_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_ldpc
                    .decode_bits_into(black_box(ch), &mut out_ldpc, &mut ws_ldpc)
                    .unwrap(),
            )
        });
    });

    let dec_syn: QcLdpcDecoder = wifi_ldpc_decoder(WIFI_Z, 1, 2, WIFI_OMS_BETA).unwrap();
    let quant = QuantParams {
        scale: WIFI_I8_SCALE,
        ..QuantParams::default()
    };
    let mut syn_app = vec![0i16; WIFI_VARS];
    let mut syn_edge = vec![0i8; dec_syn.required_edge_buffer()];
    let mut syn_scratch = vec![0i8; dec_syn.required_layer_buffer()];
    let mut out_syn = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("syndrome", |b| {
        b.iter(|| {
            syn_app.copy_from_slice(&frames.syn_i16_frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_syn
                    .decode_layered_offset_min_sum_i8(
                        black_box(&mut syn_app),
                        &mut syn_edge,
                        &mut syn_scratch,
                        &mut out_syn,
                        WIFI_MAX_ITE,
                        quant,
                    )
                    .unwrap(),
            )
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.aff_i8_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.layered_oms_i8(black_box(ch), max_ite, 1, true, &mut out_aff))
        });
    });

    group.finish();
}

fn bench_wifi_oms_f32_layered(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let graph = wifi.inner().graph();
    let frames = make_wifi_frames(&wifi, FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_oms_f32_layered");
    group.throughput(Throughput::Elements(edges));

    let mut dec_ldpc = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(WIFI_OMS_BETA),
        Schedule::Layered,
        max_ite,
    )
    .unwrap();
    dec_ldpc.set_early_termination(true);
    dec_ldpc.set_syndrome_cadence(cadence1);
    let mut ws_ldpc = dec_ldpc.workspace().unwrap();
    let mut out_ldpc = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("ldpc", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_ldpc
                    .decode_bits_into(black_box(ch), &mut out_ldpc, &mut ws_ldpc)
                    .unwrap(),
            )
        });
    });

    let dec_syn = wifi_ldpc_decoder(WIFI_Z, 1, 2, WIFI_OMS_BETA).unwrap();
    let mut syn_llr = vec![0.0f32; WIFI_VARS];
    let mut syn_edge = vec![0.0f32; dec_syn.required_edge_buffer()];
    let mut syn_scratch = vec![0.0f32; dec_syn.required_layer_buffer()];
    let mut out_syn = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("syndrome", |b| {
        b.iter(|| {
            syn_llr.copy_from_slice(&frames.f32_frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_syn
                    .decode_layered_offset_min_sum(
                        black_box(&mut syn_llr),
                        &mut syn_edge,
                        &mut syn_scratch,
                        &mut out_syn,
                        WIFI_MAX_ITE,
                    )
                    .unwrap(),
            )
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.layered_oms_f32(
                black_box(ch),
                max_ite,
                WIFI_OMS_BETA,
                true,
                &mut out_aff,
            ))
        });
    });

    group.finish();
}

fn bench_wifi_spa_f32_flooding(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let graph = wifi.inner().graph();
    let frames = make_wifi_frames(&wifi, FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_spa_f32_flooding");
    group.throughput(Throughput::Elements(edges));

    let mut dec_ldpc = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Flooding,
        max_ite,
    )
    .unwrap();
    dec_ldpc.set_early_termination(true);
    dec_ldpc.set_syndrome_cadence(cadence1);
    let mut ws_ldpc = dec_ldpc.workspace().unwrap();
    let mut out_ldpc = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("ldpc", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_ldpc
                    .decode_bits_into(black_box(ch), &mut out_ldpc, &mut ws_ldpc)
                    .unwrap(),
            )
        });
    });

    let mut ltb_dec =
        flooding::Decoder::new(build_ldpc_toolbox_matrix(wifi.inner()), Tanhf32::new());
    idx = 0;
    group.bench_function("ldpc_toolbox", |b| {
        b.iter(|| {
            let ch = &frames.f64_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(ltb_dec.decode(black_box(ch), WIFI_MAX_ITE).unwrap())
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.flooding_spa_f32(black_box(ch), max_ite, true, &mut out_aff))
        });
    });

    group.finish();
}

fn bench_wifi_spa_f32_layered(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let graph = wifi.inner().graph();
    let frames = make_wifi_frames(&wifi, FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_spa_f32_layered");
    group.throughput(Throughput::Elements(edges));

    let mut dec_ldpc = BinaryDecoder::<f32>::new(
        wifi.inner(),
        SingleParity::sum_product(),
        Schedule::Layered,
        max_ite,
    )
    .unwrap();
    dec_ldpc.set_early_termination(true);
    dec_ldpc.set_syndrome_cadence(cadence1);
    let mut ws_ldpc = dec_ldpc.workspace().unwrap();
    let mut out_ldpc = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("ldpc", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_ldpc
                    .decode_bits_into(black_box(ch), &mut out_ldpc, &mut ws_ldpc)
                    .unwrap(),
            )
        });
    });

    let mut ltb_dec =
        horizontal_layered::Decoder::new(build_ldpc_toolbox_matrix(wifi.inner()), Tanhf32::new());
    idx = 0;
    group.bench_function("ldpc_toolbox", |b| {
        b.iter(|| {
            let ch = &frames.f64_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(ltb_dec.decode(black_box(ch), WIFI_MAX_ITE).unwrap())
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.layered_spa_f32(black_box(ch), max_ite, true, &mut out_aff))
        });
    });

    group.finish();
}

fn bench_self_baselines(c: &mut Criterion) {
    // 1. Terminated SC-LDPC sliding window (L=12, Z=8, n=288, W=5)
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
    let mut sc_dec = BinaryWindowDecoder::<f32>::new(
        &sc,
        &sc_plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        5,
    )
    .unwrap();
    sc_dec.set_early_termination(false);
    let mut sc_ws = sc_dec.workspace().unwrap();
    let mut sc_out = vec![0u8; sc_cert.length()];

    // 2. GLDPC Component MAP (Hamming [7,4], 8 super-checks, n=56)
    let hamming = LocalCode::hamming(3).unwrap();
    let g_vars = 56usize;
    let mut g_off = vec![0usize];
    let mut g_v = Vec::new();
    for blk in 0..8usize {
        for j in 0..7usize {
            g_v.push(u32::try_from((blk * 7 + j * 3) % g_vars).unwrap());
        }
        g_off.push(g_v.len());
    }
    let sg = TannerGraph::from_csr(g_vars as u32, &g_off, &g_v).unwrap();
    let gldpc = GeneralizedCode::homogeneous(sg, hamming).unwrap();
    let g_cert = gldpc.certify().unwrap();
    let g_enc = BinaryEncoder::new(&g_cert).unwrap();
    let mut g_enc_ws = g_enc.workspace().unwrap();
    let g_msg = deterministic_bits_u8(g_cert.dimension(), 0x474C_4450_0001);
    let mut g_cw = vec![0u8; g_vars];
    g_enc
        .encode_bits_into(&g_msg, &mut g_cw, &mut g_enc_ws)
        .unwrap();
    let g_llrs = noisy_bpsk_llrs(&g_cw, 0.50, 0x474C_4450_0002);
    let mut g_dec = ComponentDecoder::<f32>::new(&gldpc, 1.0, Schedule::Layered, 5).unwrap();
    g_dec.set_early_termination(false);
    let mut g_ws = g_dec.workspace().unwrap();
    let mut g_out = vec![0u8; g_vars];

    // 3. Non-binary GF(16) PEG encode & decode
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
    let gf16_slab = noisy_gf16_slab(&gf16_cw, 0.50, 0x4746_3136_0002);
    let mut gf16_dec =
        QaryDecoder::<Gf16>::new(&gf16_code, Algorithm::SumProduct, Schedule::Layered, 5).unwrap();
    gf16_dec.set_early_termination(false);
    let mut gf16_dec_ws = gf16_dec.workspace().unwrap();
    let mut gf16_out = vec![Elem::<Gf16>::ZERO; gf16_cert.length()];

    // 4. Non-binary GF(256) Lab-STICC
    let nb_code = build_labsticc_code();
    let nb_frame = make_labsticc_frame(0.45);
    let mut nb_sp_l =
        QaryDecoder::<Gf256Rs>::new(&nb_code, Algorithm::SumProduct, Schedule::Layered, 5).unwrap();
    nb_sp_l.set_early_termination(false);
    let mut nb_sp_ws = nb_sp_l.workspace().unwrap();
    let mut nb_hard = [Elem::<Gf256Rs>::ZERO; 16];

    // 5. Erasure recovery plans (Wi-Fi binary + Mersenne31 PEG)
    let wifi = wifi_802_11n_rate_half();
    let info = wifi.default_information_set();
    let wifi_erased = sample_parity_erasures(WIFI_VARS, info, 162, 0x4552_4153_0002);
    let wifi_msg_bits = deterministic_bits_u8(WIFI_INFO, 0x4552_4153_0001);
    let wifi_enc = BinaryEncoder::new(&wifi).unwrap();
    let mut wifi_enc_ws = wifi_enc.workspace().unwrap();
    let mut wifi_cw_bits = vec![0u8; WIFI_VARS];
    wifi_enc
        .encode_bits_into(&wifi_msg_bits, &mut wifi_cw_bits, &mut wifi_enc_ws)
        .unwrap();
    let mut wifi_rx = vec![Elem::<Gf1>::ZERO; WIFI_VARS];
    for (i, &b) in wifi_cw_bits.iter().enumerate() {
        if !wifi_erased.contains(&i) {
            wifi_rx[i] = if b == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
    }
    let bin_rec_plan = BinaryRecoveryPlan::new(wifi.inner(), &wifi_erased).unwrap();
    let mut bin_rec_ws = bin_rec_plan.workspace().unwrap();
    let mut bin_rec_out = vec![Elem::<Gf1>::ZERO; WIFI_VARS];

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
    let m31_rec_plan = WeightedRecoveryPlan::new(&m31_code, &m31_erased).unwrap();
    let mut m31_rec_ws = m31_rec_plan.workspace().unwrap();
    let mut m31_rec_out = vec![Elem::<Mersenne31>::ZERO; 128];

    // 6. HARQ combining
    let shortened: Vec<u32> = (0..24u32).collect();
    let r1 = RateSchedule::circular(WIFI_VARS, 24, 480, &shortened).unwrap();
    let r2 = RateSchedule::circular(WIFI_VARS, 360, 480, &shortened).unwrap();
    let rx1 = noisy_bpsk_llrs(
        &deterministic_bits_u8(r1.tx_len(), 0x4841_5251_0001),
        0.7,
        1,
    );
    let rx2 = noisy_bpsk_llrs(
        &deterministic_bits_u8(r2.tx_len(), 0x4841_5251_0002),
        0.7,
        2,
    );
    let mut harq = BinaryHarq::<f32>::new(Shortening::new(WIFI_VARS, &shortened).unwrap()).unwrap();

    let mut group = c.benchmark_group("ldpc_self");
    group.throughput(Throughput::Elements(sc_cert.length() as u64));
    group.bench_function("sc_window_binary", |b| {
        b.iter(|| {
            black_box(
                sc_dec
                    .decode_bits_into(black_box(&sc_llrs), &mut sc_out, &mut sc_ws)
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements(g_vars as u64));
    group.bench_function("gldpc_component_map", |b| {
        b.iter(|| {
            black_box(
                g_dec
                    .decode_bits_into(black_box(&g_llrs), &mut g_out, &mut g_ws)
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements(gf16_cert.length() as u64));
    group.bench_function("qary_gf16_encode", |b| {
        b.iter(|| {
            gf16_enc
                .encode_into(
                    black_box(&gf16_msg),
                    black_box(&mut gf16_cw),
                    &mut gf16_enc_ws,
                )
                .unwrap();
        });
    });
    group.bench_function("qary_gf16_decode_sp", |b| {
        b.iter(|| {
            black_box(
                gf16_dec
                    .decode_soft_into(
                        black_box(gf16_slab.as_view()),
                        &mut gf16_out,
                        &mut gf16_dec_ws,
                    )
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements(160));
    group.bench_function("qary_gf256_labsticc_sp", |b| {
        b.iter(|| {
            black_box(
                nb_sp_l
                    .decode_soft_into(black_box(nb_frame.as_view()), &mut nb_hard, &mut nb_sp_ws)
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements(WIFI_VARS as u64));
    group.bench_function("erasure_recover_binary", |b| {
        b.iter(|| {
            black_box(
                bin_rec_plan
                    .recover_into(
                        black_box(&wifi_rx),
                        black_box(&mut bin_rec_out),
                        &mut bin_rec_ws,
                    )
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements(128));
    group.bench_function("erasure_recover_m31", |b| {
        b.iter(|| {
            black_box(
                m31_rec_plan
                    .recover_into(
                        black_box(&m31_rx),
                        black_box(&mut m31_rec_out),
                        &mut m31_rec_ws,
                    )
                    .unwrap(),
            )
        });
    });

    group.throughput(Throughput::Elements((r1.tx_len() + r2.tx_len()) as u64));
    group.bench_function("harq_combine_binary", |b| {
        b.iter(|| {
            harq.reset();
            harq.combine(black_box(&r1), black_box(&rx1)).unwrap();
            harq.combine(black_box(&r2), black_box(&rx2)).unwrap();
            black_box(harq.channel());
        });
    });
    group.finish();
}

fn bench_batch_scaling(c: &mut Criterion) {
    let wifi = wifi_802_11n_rate_half();
    let frames = make_wifi_frames(&wifi, FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let mut dec = BinaryDecoder::<i8>::new(
        wifi.inner(),
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        BATCH_ITERS,
    )
    .unwrap();
    dec.set_early_termination(false);

    let mut obs = Vec::with_capacity(BATCH_FRAMES * WIFI_VARS);
    for frame in 0..BATCH_FRAMES {
        obs.extend_from_slice(&frames.ldpc_i8_frames[frame % FRAME_COUNT]);
    }
    let mut ws = BatchWorkspace::new(&dec, BATCH_FRAMES).unwrap();
    let mut out = vec![Elem::<Gf1>::ZERO; BATCH_FRAMES * WIFI_VARS];
    let init_r = BpReport {
        iterations: 0,
        satisfied_checks: 0,
        active_checks: 0,
        converged: false,
    };
    let mut reports = [init_r; BATCH_FRAMES];

    let total_updates = u64::from(wifi.inner().edge_count() as u32)
        * u64::from(BATCH_ITERS)
        * (BATCH_FRAMES as u64);
    let mut group = c.benchmark_group("wifi648_batch64_scaling");
    group.throughput(Throughput::Elements(total_updates));

    group.bench_function("serial", |b| {
        b.iter(|| {
            decode_batch_into(&dec, black_box(&obs), &mut out, &mut reports, &mut ws).unwrap();
            black_box(&out);
        });
    });

    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(BenchmarkId::new("parallel", threads), &threads, |b, _| {
            b.iter(|| {
                pool.install(|| {
                    decode_batch_par_into(&dec, black_box(&obs), &mut out, &mut reports, &mut ws)
                        .unwrap();
                });
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn verified_criterion() -> Criterion {
    let report = verify_all();
    assert_eq!(report.basis_vectors_verified, WIFI_INFO);
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .configure_from_args()
}

criterion_group! {
    name = benches;
    config = verified_criterion();
    targets =
        bench_wifi_encode,
        bench_wifi_oms_i8_layered,
        bench_wifi_oms_f32_layered,
        bench_wifi_spa_f32_flooding,
        bench_wifi_spa_f32_layered,
        bench_self_baselines,
        bench_batch_scaling
}
criterion_main!(benches);
