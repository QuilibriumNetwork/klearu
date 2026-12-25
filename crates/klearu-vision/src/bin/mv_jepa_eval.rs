//! Real-Model Empirical Evaluation Suite for Systems N, O, P, Q, R, T, and U (`mv_jepa_eval`).
//!
//! Runs all 7 mathematical acceleration / geometric world-model systems on the real downloaded
//! public Hugging Face JEPA checkpoints:
//! - `models/jepa/vjepa2_vitl/` (304M, 3D ViT-L/16 + 12L Predictor)
//! - `models/jepa/ijepa_vith14/` (632M, ViT-H/14)
//! using real photographic images (`cat.png`, `img.png`, `t2i_control.png`).
//!
//! Systems evaluated:
//! 1. System N: `SquareRootKalmanFilter` + `solve_dare_sda` + `LqrController`
//! 2. System O: `SignatureJepaPredictor` + Depth-2 Lyndon Log-Signatures + Lévy Areas
//! 3. System R: `GrassmannGeodesicPredictor` (`Gr(k, 1024)`) + `karcher_mean`
//! 4. System Q: `Lorentz` Hyperbolic (`H^d_k`) vs Euclidean + `LorentzAttention`
//! 5. System P: `TensorTrainMatrix` (TT-SVD & 2-Site DMRG) on real `V-JEPA 2-L` weights
//! 6. System T: `align_dynamics_sylvester` Cross-Model Koopman Alignment
//! 7. System U: `compress_schur_ssm` Balanced Truncation & Hankel Singular Values

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use klearu_accel::balanced_truncation::{
    compress_schur_ssm, schur_ssm_to_lds, select_rank_for_h_inf_tol, LinearDynamicalSystem,
};
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::grassmann::{karcher_mean, GrassmannGeodesicPredictor, GrassmannSubspace};
use klearu_accel::lorentz::{
    busemann_horosphere_projection, einstein_midpoint, exp_map as lorentz_exp_map,
    lorentz_distance, minkowski_dot, origin as lorentz_origin, project_hyperboloid,
    LorentzAttention,
};
use klearu_accel::riccati::{solve_dare_sda, LqrController, SquareRootKalmanFilter};
use klearu_accel::schur_ssm::{SchurSsmConfig, SchurSsmLayer};
use klearu_accel::signature::{PathSignature, SignatureJepaPredictor};
use klearu_accel::sylvester::{align_dynamics_sylvester, real_schur_decomposition};
use klearu_accel::tensor_train::TensorTrainMatrix;

use klearu_vision::model::jepa::{
    mean_pool_tokens, IJepaModel, JepaModel, JepaQkvProj, Rope3dConvention, VJepa2Model,
};
use klearu_vision::preprocess::{normalize, PreprocessConfig};
use klearu_vision::weight::load_jepa_from_dir;

fn main() {
    let t_total = Instant::now();
    println!("================================================================================");
    println!("  Klearu Real-Model Empirical Evaluation: Systems N, O, P, Q, R, T, U");
    println!("  Checkpoints: models/jepa/vjepa2_vitl (304M) & models/jepa/ijepa_vith14 (632M)");
    println!("================================================================================\n");

    // Load real images
    let cat_img = load_rgb_image(Path::new("cat.png")).expect("failed to load cat.png");
    let scene_img = load_rgb_image(Path::new("img.png")).expect("failed to load img.png");
    let ctrl_img =
        load_rgb_image(Path::new("t2i_control.png")).expect("failed to load t2i_control.png");
    println!(
        "Loaded real images: cat.png ({}x{}), img.png ({}x{}), t2i_control.png ({}x{})\n",
        cat_img.w, cat_img.h, scene_img.w, scene_img.h, ctrl_img.w, ctrl_img.h
    );

    // -----------------------------------------------------------------------
    // Load real V-JEPA 2 ViT-L checkpoint once and reuse across N, O, R, P, T, U (+ Q)
    // -----------------------------------------------------------------------
    let t_load_v = Instant::now();
    let mut vjepa2 = match load_jepa_from_dir(Path::new("models/jepa/vjepa2_vitl"))
        .expect("failed to load models/jepa/vjepa2_vitl")
    {
        JepaModel::VJepa2(m) => m,
        _ => panic!("expected VJepa2 model in models/jepa/vjepa2_vitl"),
    };
    vjepa2.set_rope_convention(Rope3dConvention::Vjepa2Hf);
    println!(
        "Loaded real V-JEPA 2 ViT-L in {:.2} s (hidden={}, layers={}, predictor={}L, RoPE={:?})\n",
        t_load_v.elapsed().as_secs_f64(),
        vjepa2.config.hidden_size,
        vjepa2.config.num_hidden_layers,
        vjepa2.config.pred_num_hidden_layers,
        vjepa2.rope.convention
    );

    // Generate & encode shared real photographic video clips on V-JEPA 2-L:
    // Clip 1: 16-frame pan + zoom + rotation on cat.png (both full-clip & boundary-free causal sliding-window)
    let clip1 = encode_pan_zoom_rot_suite(&vjepa2, &cat_img, &scene_img);

    // Clip 2: 24-frame CW & CCW circular camera-orbit clips on img.png (grid_t = 12 tubelets each)
    let clip2 = encode_circular_orbit_suite(&vjepa2, &scene_img);

    // Run Systems N, O, R, P, T, U on real V-JEPA 2-L
    eval_system_n(&clip1);
    eval_system_o(&vjepa2, &clip1, &clip2);
    eval_system_r(&clip1, &clip2);
    eval_system_p(&vjepa2, &cat_img);
    eval_system_t(&clip2);
    eval_system_u(&clip2);

    // Also encode 21-crop visual containment tree on V-JEPA 2-L before freeing it, then run System Q on I-JEPA ViT-H/14!
    let vjepa2_cat_tree = encode_tree_vjepa2(&vjepa2, &cat_img);
    drop(vjepa2);

    // Load real I-JEPA ViT-H/14 (632M) for System Q
    let t_load_i = Instant::now();
    let ijepa = match load_jepa_from_dir(Path::new("models/jepa/ijepa_vith14"))
        .expect("failed to load models/jepa/ijepa_vith14")
    {
        JepaModel::IJepa(m) => m,
        _ => panic!("expected IJepa model in models/jepa/ijepa_vith14"),
    };
    println!(
        "Loaded real I-JEPA ViT-H/14 in {:.2} s (hidden={}, layers={}, heads={})\n",
        t_load_i.elapsed().as_secs_f64(),
        ijepa.config.hidden_size,
        ijepa.config.num_hidden_layers,
        ijepa.config.num_attention_heads
    );

    eval_system_q(&ijepa, &cat_img, &scene_img, &ctrl_img, &vjepa2_cat_tree);

    println!(
        "================================================================================\n\
         All 7 real-model evaluations (Systems N, O, P, Q, R, T, U) completed in {:.2} s.\n\
         ================================================================================",
        t_total.elapsed().as_secs_f64()
    );
}

// ===========================================================================
// Shared Real Video Encodings
// ===========================================================================

struct PanZoomRotSuite {
    grid_t: usize,
    ctx_t: usize,
    fut_t: usize,
    spatial: usize,
    dim: usize,
    /// Full 16-frame normal clip tokens `[grid_t * spatial * dim]` (bidirectional 3D ViT).
    full_tokens: Vec<f32>,
    /// Strictly causal context prefix (`0..ctx_t` tubelets) tokens `[ctx_t * spatial * dim]`.
    ctx_tokens: Vec<f32>,
    /// Meta 12L Predictor forecasts for `t = ctx_t..grid_t` `[fut_t * spatial * dim]`.
    pred12_tokens: Vec<f32>,
    pred12_ms: f64,
    /// Strictly causal boundary-free sliding-window stream `[grid_t * spatial * dim]`:
    /// every tubelet `t` is encoded at identical slot `t_local=1` of a causal 4-frame window
    /// `[frames 2t-2..2t+2]`, eliminating bidirectional right-edge boundary shifts!
    stream_tokens: Vec<f32>,
    /// Causal sliding-window tubelet `t = 6` (frames `12..14`) under normal continuation.
    t6_normal_tokens: Vec<f32>,
    /// Causal sliding-window tubelet `t = 6` (frames `12..14`) under mild occlusion + Gaussian noise.
    t6_occluded_tokens: Vec<f32>,
    /// Causal sliding-window tubelet `t = 6` (frames `12..14`) under abrupt scene cut to `img.png`.
    t6_scenecut_tokens: Vec<f32>,
}

fn encode_pan_zoom_rot_suite(
    model: &VJepa2Model,
    cat_img: &RgbImage,
    scene_img: &RgbImage,
) -> PanZoomRotSuite {
    println!("--- [Prep A] Encoding 16-frame Real Pan+Zoom+Rot Clips on V-JEPA 2-L ---");
    let num_frames = 16usize;
    let img_size = model.config.image_size;
    let dim = model.config.hidden_size;
    let cfg = PreprocessConfig::imagenet();
    let frame_elems = 3 * img_size * img_size;

    // Generate smooth 16-frame photographic pan + zoom + rotation clip on cat.png
    let mut normal_video = Vec::with_capacity(num_frames * frame_elems);
    for f in 0..num_frames {
        let alpha = f as f32 / (num_frames - 1) as f32;
        let zoom = 0.84 - 0.14 * alpha;
        let cx = 0.42 + 0.16 * alpha;
        let cy = 0.44 + 0.12 * alpha;
        let angle_rad = (-6.0 + 12.0 * alpha) * (std::f32::consts::PI / 180.0);
        let mut frame = crop_pan_zoom_rot_chw(cat_img, cx, cy, zoom, angle_rad, img_size);
        normalize(&mut frame, 3, img_size, img_size, &cfg.mean, &cfg.std);
        normal_video.extend_from_slice(&frame);
    }

    let t0 = Instant::now();
    let (full_tokens, grid_t, grid_h, grid_w) =
        model.forward_video_tokens(&normal_video, num_frames, img_size, img_size);
    let enc_full_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let spatial = grid_h * grid_w;
    let ctx_t = 5usize; // frames 0..10 -> tubelets 0..5; future = dt=1,2,3 (tubelets 5,6,7)
    let fut_t = grid_t - ctx_t;

    // Strictly causal context encoding (frames 0..10) for Meta 12L Predictor
    let (ctx_tokens, _, _, _) =
        model.forward_video_tokens(&normal_video[..ctx_t * 2 * frame_elems], ctx_t * 2, img_size, img_size);

    // Run Meta's real 12L Predictor on future tubelets t = 5, 6, 7
    let ctx_pos = make_grid_pos(0, ctx_t, grid_h, grid_w);
    let tgt_pos = make_grid_pos(ctx_t, grid_t, grid_h, grid_w);
    let t_p = Instant::now();
    let pred12_tokens = model.predict_masked(&ctx_tokens, &ctx_pos, &tgt_pos);
    let pred12_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    // Boundary-free causal 4-frame sliding-window encoding for t = 0..grid_t
    // Window for tubelet t: [prev_tubelet (2 frames), curr_tubelet (2 frames)] -> take slot t_local=1!
    let t_sw = Instant::now();
    let mut stream_tokens = Vec::with_capacity(grid_t * spatial * dim);
    let mut win_buf = vec![0.0f32; 4 * frame_elems];
    for t in 0..grid_t {
        let prev_t = t.saturating_sub(1);
        win_buf[0..2 * frame_elems]
            .copy_from_slice(&normal_video[prev_t * 2 * frame_elems..(prev_t + 1) * 2 * frame_elems]);
        win_buf[2 * frame_elems..4 * frame_elems]
            .copy_from_slice(&normal_video[t * 2 * frame_elems..(t + 1) * 2 * frame_elems]);
        let (wtoks, _, _, _) = model.forward_video_tokens(&win_buf, 4, img_size, img_size);
        stream_tokens.extend_from_slice(&wtoks[spatial * dim..2 * spatial * dim]);
    }
    let sw_ms = t_sw.elapsed().as_secs_f64() * 1000.0;

    // Normal t=6 (frames 12..14) from identical 4-frame causal window [frames 10,11,12,13]
    let t6_normal_tokens = stream_tokens[6 * spatial * dim..7 * spatial * dim].to_vec();

    // Mild occlusion + noise at frames 12..13 inside identical 4-frame causal window [10,11,occ12,occ13]
    win_buf[0..2 * frame_elems].copy_from_slice(&normal_video[10 * frame_elems..12 * frame_elems]);
    for local_f in 0..2 {
        let f = 12 + local_f;
        let alpha = f as f32 / (num_frames - 1) as f32;
        let zoom = 0.84 - 0.14 * alpha;
        let cx = 0.42 + 0.16 * alpha;
        let cy = 0.44 + 0.12 * alpha;
        let angle_rad = (-6.0 + 12.0 * alpha) * (std::f32::consts::PI / 180.0);
        let mut frame = crop_pan_zoom_rot_chw(cat_img, cx, cy, zoom, angle_rad, img_size);
        inject_mild_occlusion_and_noise(&mut frame, img_size, 0.15, 0.35, 0xCAFE_0000 + f as u64);
        normalize(&mut frame, 3, img_size, img_size, &cfg.mean, &cfg.std);
        win_buf[(2 + local_f) * frame_elems..(3 + local_f) * frame_elems].copy_from_slice(&frame);
    }
    let (occ_toks, _, _, _) = model.forward_video_tokens(&win_buf, 4, img_size, img_size);
    let t6_occluded_tokens = occ_toks[spatial * dim..2 * spatial * dim].to_vec();

    // Abrupt scene cut to img.png at frames 12..13 inside identical 4-frame causal window [10,11,img,img]
    win_buf[0..2 * frame_elems].copy_from_slice(&normal_video[10 * frame_elems..12 * frame_elems]);
    let mut scene_frame = resize_center_crop_chw(scene_img, img_size);
    normalize(&mut scene_frame, 3, img_size, img_size, &cfg.mean, &cfg.std);
    win_buf[2 * frame_elems..3 * frame_elems].copy_from_slice(&scene_frame);
    win_buf[3 * frame_elems..4 * frame_elems].copy_from_slice(&scene_frame);
    let (cut_toks, _, _, _) = model.forward_video_tokens(&win_buf, 4, img_size, img_size);
    let t6_scenecut_tokens = cut_toks[spatial * dim..2 * spatial * dim].to_vec();

    println!(
        "  16f cat.png pan+zoom+rot: grid=({}t x {}h x {}w), full enc={:.1} ms, causal 4f-stream={:.1} ms, 12L pred={:.1} ms\n",
        grid_t, grid_h, grid_w, enc_full_ms, sw_ms, pred12_ms
    );

    PanZoomRotSuite {
        grid_t,
        ctx_t,
        fut_t,
        spatial,
        dim,
        full_tokens,
        ctx_tokens,
        pred12_tokens,
        pred12_ms,
        stream_tokens,
        t6_normal_tokens,
        t6_occluded_tokens,
        t6_scenecut_tokens,
    }
}

struct CircularOrbitSuite {
    grid_t: usize,
    ctx_t: usize,
    fut_t: usize,
    spatial: usize,
    dim: usize,
    cw_full_tokens: Vec<f32>,
    ccw_full_tokens: Vec<f32>,
    cw_ctx_tokens: Vec<f32>,
    ccw_ctx_tokens: Vec<f32>,
    cw_pred12_tokens: Vec<f32>,
    cw_pred12_ms: f64,
}

fn encode_circular_orbit_suite(model: &VJepa2Model, scene_img: &RgbImage) -> CircularOrbitSuite {
    println!("--- [Prep B] Encoding 24-frame CW & CCW Circular Orbit Clips on V-JEPA 2-L ---");
    let num_frames = 24usize;
    let img_size = model.config.image_size;
    let dim = model.config.hidden_size;
    let cfg = PreprocessConfig::imagenet();
    let frame_elems = 3 * img_size * img_size;

    let build_orbit = |sign: f32| -> Vec<f32> {
        let mut vid = Vec::with_capacity(num_frames * frame_elems);
        for f in 0..num_frames {
            // 1.0 full revolution over 24 frames: frame 0 and frame 23 return near theta=0
            let theta = sign * 2.0 * std::f32::consts::PI * (f as f32 / (num_frames - 1) as f32);
            let cx = 0.50 + 0.14 * theta.cos();
            let cy = 0.50 + 0.14 * theta.sin();
            let zoom = 0.64 + 0.04 * (2.0 * theta).cos();
            let mut frame = crop_pan_zoom_rot_chw(scene_img, cx, cy, zoom, 0.0, img_size);
            normalize(&mut frame, 3, img_size, img_size, &cfg.mean, &cfg.std);
            vid.extend_from_slice(&frame);
        }
        vid
    };

    let cw_vid = build_orbit(1.0);
    let ccw_vid = build_orbit(-1.0);

    let t0 = Instant::now();
    let (cw_full_tokens, grid_t, grid_h, grid_w) =
        model.forward_video_tokens(&cw_vid, num_frames, img_size, img_size);
    let (ccw_full_tokens, _, _, _) =
        model.forward_video_tokens(&ccw_vid, num_frames, img_size, img_size);
    let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let spatial = grid_h * grid_w;
    let ctx_t = 8usize; // frames 0..16 -> tubelets 0..8; future = dt=1..4 (tubelets 8..12)
    let fut_t = grid_t - ctx_t;

    let (cw_ctx_tokens, _, _, _) =
        model.forward_video_tokens(&cw_vid[..ctx_t * 2 * frame_elems], ctx_t * 2, img_size, img_size);
    let (ccw_ctx_tokens, _, _, _) =
        model.forward_video_tokens(&ccw_vid[..ctx_t * 2 * frame_elems], ctx_t * 2, img_size, img_size);

    let ctx_pos = make_grid_pos(0, ctx_t, grid_h, grid_w);
    let tgt_pos = make_grid_pos(ctx_t, grid_t, grid_h, grid_w);
    let t_p = Instant::now();
    let cw_pred12_tokens = model.predict_masked(&cw_ctx_tokens, &ctx_pos, &tgt_pos);
    let cw_pred12_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    println!(
        "  24f img.png CW+CCW orbits: grid=({}t x {}h x {}w), both enc={:.1} ms, CW 12L pred(dt=1..4)={:.1} ms\n",
        grid_t, grid_h, grid_w, enc_ms, cw_pred12_ms
    );

    CircularOrbitSuite {
        grid_t,
        ctx_t,
        fut_t,
        spatial,
        dim,
        cw_full_tokens,
        ccw_full_tokens,
        cw_ctx_tokens,
        ccw_ctx_tokens,
        cw_pred12_tokens,
        cw_pred12_ms,
    }
}

// ===========================================================================
// 1. System N: SquareRootKalmanFilter + solve_dare_sda + LqrController
// ===========================================================================

fn eval_system_n(clip: &PanZoomRotSuite) {
    println!("================================================================================");
    println!("  [1] SYSTEM N: SquareRootKalmanFilter + DARE-SDA + LqrController (V-JEPA 2-L)");
    println!("================================================================================");

    let r = 16usize;
    let dim = clip.dim;
    let spatial = clip.spatial;
    let ctx_t = clip.ctx_t;

    // Use the strictly causal, boundary-free 4-frame sliding-window V-JEPA 2 stream!
    // Every tubelet t=0..8 has zero future lookahead AND identical temporal-boundary geometry.
    let stream_ctx = &clip.stream_tokens[..ctx_t * spatial * dim];
    let pod = PodModel::fit(stream_ctx, ctx_t * spatial, dim, r);
    let ctx_coeffs = pod.project_batch(stream_ctx, ctx_t * spatial);
    let (a_mat, q_emp_patch) = fit_linear_dynamics_and_cov(&ctx_coeffs, ctx_t, spatial, r, 1e-2);
    let q_sqrt_patch = cholesky_lower_spd(&q_emp_patch, r, 1e-6);

    let stream_pools: Vec<Vec<f32>> = (0..clip.grid_t)
        .map(|t| mean_pool_tokens(&clip.stream_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim))
        .collect();
    let stream_pool_c: Vec<Vec<f64>> = stream_pools.iter().map(|z| pod.project_vec(z)).collect();

    // Calibrate pooled-frame process noise Q_pool_sqrt from empirical context pooled residuals
    let mut pool_res_sq = 0.0f64;
    for t in 0..(ctx_t - 1) {
        let pred = matvec_f64(&a_mat, &stream_pool_c[t], r, r);
        for i in 0..r {
            let e = stream_pool_c[t + 1][i] - pred[i];
            pool_res_sq += e * e;
        }
    }
    let pool_res_var = (pool_res_sq / ((ctx_t - 1) as f64)).max(1e-6);
    let patch_trace_q: f64 = (0..r).map(|i| q_emp_patch[i * r + i]).sum();
    let pool_q_scale = (pool_res_var / patch_trace_q.max(1e-9)).sqrt().clamp(0.05, 1.0);
    let q_sqrt_pool: Vec<f64> = q_sqrt_patch.iter().map(|&v| v * pool_q_scale).collect();

    let h_eye = eye_f64(r);
    let r_obs_patch = scale_eye_f64(r, 0.1 * (patch_trace_q / r as f64).sqrt().max(1e-3));
    let r_obs_pool = scale_eye_f64(r, 0.1 * (pool_res_var / r as f64).sqrt().max(1e-3));

    // --- 1A. Multi-step Forecast + Uncertainty Growth tr(P_{t+k}) on Causal Sliding Stream ---
    let t_kf = Instant::now();
    let init_s_pool = scale_eye_f64(r, 0.25 * (pool_res_var / r as f64).sqrt().max(1e-3));
    let mut kf_pool =
        SquareRootKalmanFilter::new(stream_pool_c[0].clone(), init_s_pool, a_mat.clone(), q_sqrt_pool.clone())
            .expect("kf_pool init");
    for t in 1..ctx_t {
        kf_pool.predict(None);
        let _ = kf_pool.update(&stream_pool_c[t], &h_eye, &r_obs_pool, r);
    }
    let tr_p0: f64 = kf_pool.sqrt_cov.iter().map(|&v| v * v).sum();
    let multistep_pool = kf_pool.predict_multistep(clip.fut_t);
    let kf_pool_ms = t_kf.elapsed().as_secs_f64() * 1000.0;

    let t_kfp = Instant::now();
    let init_s_patch = scale_eye_f64(r, 0.25 * (patch_trace_q / r as f64).sqrt().max(1e-3));
    let patch_kfs: Vec<SquareRootKalmanFilter> = (0..spatial)
        .map(|p| {
            let mut kf = SquareRootKalmanFilter::new(
                ctx_coeffs[p * r..(p + 1) * r].to_vec(),
                init_s_patch.clone(),
                a_mat.clone(),
                q_sqrt_patch.clone(),
            )
            .expect("patch kf init");
            for t in 1..ctx_t {
                kf.predict(None);
                let obs = &ctx_coeffs[(t * spatial + p) * r..(t * spatial + p + 1) * r];
                let _ = kf.update(obs, &h_eye, &r_obs_patch, r);
            }
            kf
        })
        .collect();
    let patch_rollouts: Vec<Vec<(Vec<f64>, f64)>> =
        patch_kfs.iter().map(|kf| kf.predict_multistep(clip.fut_t)).collect();
    let kf_patch_ms = t_kfp.elapsed().as_secs_f64() * 1000.0;

    println!(
        "  Causal Sliding-Window V-JEPA 2 Stream | POD rank r={r} | Pooled SRKF={:.3} ms | 256-Patch SRKF={:.2} ms",
        kf_pool_ms, kf_patch_ms
    );
    println!(
        "  Filtered posterior uncertainty tr(P_{{t|t}}) = {:.5} (pooled), {:.5} (patch)\n",
        tr_p0,
        patch_kfs[0].sqrt_cov.iter().map(|&v| v * v).sum::<f64>()
    );
    println!(
        "  {:>4} | {:>12} | {:>12} | {:>13} | {:>13} | {:>12} | {:>12}",
        "dt",
        "Static Pool",
        "SRKF Pool",
        "Static Patch",
        "SRKF Patch",
        "tr(P) Pool",
        "tr(P) Patch"
    );
    println!("  {}", "-".repeat(94));

    let last_ctx_pool = &stream_pools[ctx_t - 1];
    let last_ctx_c = &stream_pool_c[ctx_t - 1];
    let last_ctx_tokens = &clip.stream_tokens[(ctx_t - 1) * spatial * dim..ctx_t * spatial * dim];

    for step in 0..clip.fut_t {
        let dt = step + 1;
        let true_t = ctx_t + step;
        let true_pool = &stream_pools[true_t];
        let true_slice = &clip.stream_tokens[true_t * spatial * dim..(true_t + 1) * spatial * dim];

        let (ref c_hat, tr_p_pool) = multistep_pool[step];
        let z_hat_pool = pod.reconstruct_residual(last_ctx_pool, last_ctx_c, c_hat);

        let mut z_hat_patches = vec![0.0f32; spatial * dim];
        let mut tr_p_patch_sum = 0.0f64;
        for p in 0..spatial {
            let (ref cp_hat, tr_p) = patch_rollouts[p][step];
            tr_p_patch_sum += tr_p;
            let z_last_p = &last_ctx_tokens[p * dim..(p + 1) * dim];
            let c_last_p = &ctx_coeffs[((ctx_t - 1) * spatial + p) * r..((ctx_t - 1) * spatial + p + 1) * r];
            let zp = pod.reconstruct_residual(z_last_p, c_last_p, cp_hat);
            z_hat_patches[p * dim..(p + 1) * dim].copy_from_slice(&zp);
        }

        println!(
            "  +{:<3} | {:>12.5} | {:>12.5} | {:>13.5} | {:>13.5} | {:>12.4} | {:>12.4}",
            dt,
            cosine_f32(last_ctx_pool, true_pool),
            cosine_f32(&z_hat_pool, true_pool),
            mean_patch_cosine(last_ctx_tokens, true_slice, spatial, dim),
            mean_patch_cosine(&z_hat_patches, true_slice, spatial, dim),
            tr_p_pool,
            tr_p_patch_sum / spatial as f64,
        );
    }

    // --- 1B. Mahalanobis Surprise Anomaly Detection at t=6 (Frames 12-13) ---
    // Compare BOTH:
    //  (i) Pure r=16 POD SRKF (Hotelling T^2 in-subspace only — reveals Jackson-Mudholkar OOD orthogonality!)
    // (ii) Augmented (r+1)=17 POD + Orthogonal-Residual SRKF (tracks ||(I - U U^T)(z - mean)||_2!)
    // (iii) Isotropic JL-32 SRKF (random orthogonal projection R^{1024}->R^{32} with zero blind spot!)
    let t5_pool = &stream_pools[5];
    let t5_pool_c = pod.project_vec(t5_pool);
    kf_pool.predict(None);
    let _ = kf_pool.update(&t5_pool_c, &h_eye, &r_obs_pool, r);
    kf_pool.predict(None); // prior for t=6

    // Build (r+1)-dim augmented SRKF: state = [c_1..c_r, e_perp] where e_perp = ||(I - U U^T)(z - mean)||_2
    let orth_res_norm = |z: &[f32]| -> f64 {
        let c = pod.project_vec(z);
        let rec = pod.reconstruct(&c);
        z.iter()
            .zip(rec.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let r_aug = r + 1;
    let mut a_aug = vec![0.0f64; r_aug * r_aug];
    for i in 0..r {
        for j in 0..r {
            a_aug[i * r_aug + j] = a_mat[i * r + j];
        }
    }
    a_aug[r * r_aug + r] = 1.0; // persistent random walk on orthogonal residual energy
    let ctx_orth: Vec<f64> = (0..ctx_t).map(|t| orth_res_norm(&stream_pools[t])).collect();
    let orth_step_var = (0..(ctx_t - 1))
        .map(|t| (ctx_orth[t + 1] - ctx_orth[t]).powi(2))
        .sum::<f64>()
        / ((ctx_t - 1) as f64);
    let orth_q_std = orth_step_var.sqrt().max(0.15);

    let mut q_sqrt_aug = vec![0.0f64; r_aug * r_aug];
    for i in 0..r {
        for j in 0..r {
            q_sqrt_aug[i * r_aug + j] = q_sqrt_pool[i * r + j];
        }
    }
    q_sqrt_aug[r * r_aug + r] = orth_q_std;
    let h_aug = eye_f64(r_aug);
    let mut r_obs_aug = vec![0.0f64; r_aug * r_aug];
    for i in 0..r {
        r_obs_aug[i * r_aug + i] = r_obs_pool[i * r + i];
    }
    r_obs_aug[r * r_aug + r] = 0.1 * orth_q_std;
    let mut init_s_aug = vec![0.0f64; r_aug * r_aug];
    for i in 0..r {
        init_s_aug[i * r_aug + i] = 0.25 * (pool_res_var / r as f64).sqrt().max(1e-3);
    }
    init_s_aug[r * r_aug + r] = 0.25 * orth_q_std;

    let make_aug_obs = |z: &[f32]| -> Vec<f64> {
        let mut v = pod.project_vec(z);
        v.push(orth_res_norm(z));
        v
    };
    let mut kf_aug = SquareRootKalmanFilter::new(
        make_aug_obs(&stream_pools[0]),
        init_s_aug,
        a_aug,
        q_sqrt_aug,
    )
    .expect("kf_aug");
    for t in 1..=5 {
        kf_aug.predict(None);
        let _ = kf_aug.update(&make_aug_obs(&stream_pools[t]), &h_aug, &r_obs_aug, r_aug);
    }
    kf_aug.predict(None); // prior for t=6

    // Build Isotropic JL-32 SRKF (random orthogonal projection R^{1024}->R^{32} preserving all 1024 dims!)
    let d_jl = 32usize;
    let jl_proj = random_orthonormal_matrix(dim, d_jl, 0x5157_E34E);
    let project_jl = |z: &[f32]| -> Vec<f64> {
        let mut out = vec![0.0f64; d_jl];
        for i in 0..dim {
            let v = z[i] as f64;
            for j in 0..d_jl {
                out[j] += v * (jl_proj[i * d_jl + j] as f64);
            }
        }
        out
    };
    // Fit simple damped random-walk / ridge dynamics on JL-32 patch transitions
    let mut jl_ctx_patches = vec![0.0f64; ctx_t * spatial * d_jl];
    for idx in 0..(ctx_t * spatial) {
        let z = &stream_ctx[idx * dim..(idx + 1) * dim];
        let p = project_jl(z);
        jl_ctx_patches[idx * d_jl..(idx + 1) * d_jl].copy_from_slice(&p);
    }
    let (a_jl, q_jl_patch) = fit_linear_dynamics_and_cov(&jl_ctx_patches, ctx_t, spatial, d_jl, 1e-1);
    let jl_pools: Vec<Vec<f64>> = (0..6).map(|t| project_jl(&stream_pools[t])).collect();
    let mut jl_res_sq = 0.0f64;
    for t in 0..(ctx_t - 1) {
        let pred = matvec_f64(&a_jl, &jl_pools[t], d_jl, d_jl);
        for i in 0..d_jl {
            jl_res_sq += (jl_pools[t + 1][i] - pred[i]).powi(2);
        }
    }
    let jl_res_var = (jl_res_sq / ((ctx_t - 1) as f64)).max(1e-6);
    let jl_patch_tr: f64 = (0..d_jl).map(|i| q_jl_patch[i * d_jl + i]).sum();
    let jl_scale = (jl_res_var / jl_patch_tr.max(1e-9)).sqrt().clamp(0.05, 1.0);
    let q_jl_sqrt: Vec<f64> = cholesky_lower_spd(&q_jl_patch, d_jl, 1e-6)
        .into_iter()
        .map(|v| v * jl_scale)
        .collect();
    let h_jl = eye_f64(d_jl);
    let r_jl = scale_eye_f64(d_jl, 0.1 * (jl_res_var / d_jl as f64).sqrt().max(1e-3));
    let mut kf_jl = SquareRootKalmanFilter::new(
        jl_pools[0].clone(),
        scale_eye_f64(d_jl, 0.25 * (jl_res_var / d_jl as f64).sqrt().max(1e-3)),
        a_jl,
        q_jl_sqrt,
    )
    .expect("kf_jl");
    for t in 1..=5 {
        kf_jl.predict(None);
        let _ = kf_jl.update(&jl_pools[t], &h_jl, &r_jl, d_jl);
    }
    kf_jl.predict(None); // prior for t=6

    let anomaly_cases = [
        ("Normal continuation (cat.png f12-13)", &clip.t6_normal_tokens),
        ("Mild occlusion + noise (cat.png f12-13)", &clip.t6_occluded_tokens),
        ("Abrupt scene cut (img.png f12-13)", &clip.t6_scenecut_tokens),
    ];

    println!("\n  Mahalanobis Surprise Anomaly Detection at Frame t=12..13 (Causal Sliding-Window Tubelet 6):");
    println!(
        "  {:<40} | {:>10} | {:>9} | {:>10} | {:>9} | {:>10} | {:>9} | {:>8}",
        "Condition", "POD16 Mhl", "POD Ratio", "POD+Q Mhl", "Aug Ratio", "JL32 Mhl", "JL Ratio", "Cos(t5,t6)"
    );
    println!("  {}", "-".repeat(122));

    let mut base_pod = 1.0f64;
    let mut base_aug = 1.0f64;
    let mut base_jl = 1.0f64;

    for (idx, (label, toks)) in anomaly_cases.iter().enumerate() {
        let z_pool = mean_pool_tokens(toks, spatial, dim);
        let cos_t5 = cosine_f32(&z_pool, t5_pool);

        let st_pod = kf_pool.clone().update(&pod.project_vec(&z_pool), &h_eye, &r_obs_pool, r);
        let st_aug = kf_aug.clone().update(&make_aug_obs(&z_pool), &h_aug, &r_obs_aug, r_aug);
        let st_jl = kf_jl.clone().update(&project_jl(&z_pool), &h_jl, &r_jl, d_jl);

        if idx == 0 {
            base_pod = st_pod.mahalanobis_surprise.max(1e-12);
            base_aug = st_aug.mahalanobis_surprise.max(1e-12);
            base_jl = st_jl.mahalanobis_surprise.max(1e-12);
        }

        println!(
            "  {:<40} | {:>10.2} | {:>8.2}x | {:>10.2} | {:>8.2}x | {:>10.2} | {:>8.2}x | {:>8.5}",
            label,
            st_pod.mahalanobis_surprise,
            st_pod.mahalanobis_surprise / base_pod,
            st_aug.mahalanobis_surprise,
            st_aug.mahalanobis_surprise / base_aug,
            st_jl.mahalanobis_surprise,
            st_jl.mahalanobis_surprise / base_jl,
            cos_t5
        );
    }

    // --- 1C. DARE-SDA + LqrController Optimal Latent Steering (Frame 0 -> Final Frame) ---
    let b_mat = eye_f64(r);
    let q_lqr = eye_f64(r);
    let r_lqr = scale_eye_f64(r, 2.0);

    let t_dare = Instant::now();
    let sol = solve_dare_sda(&a_mat, &b_mat, &q_lqr, &r_lqr, r, r, 100, 1e-12)
        .expect("solve_dare_sda failed");
    let dare_ms = t_dare.elapsed().as_secs_f64() * 1000.0;

    let lqr = LqrController::from_solution(&sol);
    let a_cl = lqr.closed_loop_matrix(&a_mat, &b_mat);
    let rho_open = spectral_radius_schur(&a_mat, r);
    let rho_closed = spectral_radius_schur(&a_cl, r);

    println!("\n  DARE-SDA & LQR Latent Steering (Frame 0 -> Frame 14-15, dim={r}, Q=I, R=2I):");
    println!(
        "  SDA iters = {} | DARE residual = {:.3e} | solve time = {:.3} ms | rho(A_open) = {:.5} -> rho(A_cl) = {:.5} (stable={})",
        sol.iters,
        sol.residual_norm,
        dare_ms,
        rho_open,
        rho_closed,
        rho_closed < 1.0
    );

    let x_start = stream_pool_c[0].clone();
    let x_goal = stream_pool_c[clip.grid_t - 1].clone();
    let goal_full = &stream_pools[clip.grid_t - 1];
    let ax_goal = matvec_f64(&a_mat, &x_goal, r, r);
    let u_ff: Vec<f64> = (0..r).map(|i| x_goal[i] - ax_goal[i]).collect();

    println!(
        "  {:>4} | {:>14} | {:>14} | {:>14}",
        "step", "||x - x_goal||", "||u_fb||_2", "Full-Space Cos"
    );
    println!("  {}", "-".repeat(56));
    let mut x_curr = x_start;
    for step in 0..=10 {
        let dist = l2_diff(&x_curr, &x_goal);
        let u_fb = lqr.action(&x_curr, &x_goal);
        let u_fb_norm = l2_norm_f64(&u_fb);
        let z_curr = pod.reconstruct_residual(goal_full, &x_goal, &x_curr);
        let cos_goal = cosine_f32(&z_curr, goal_full);
        println!(
            "  {:>4} | {:>14.6} | {:>14.6} | {:>14.6}",
            step, dist, u_fb_norm, cos_goal
        );
        let ax = matvec_f64(&a_mat, &x_curr, r, r);
        for i in 0..r {
            x_curr[i] = ax[i] + u_fb[i] + u_ff[i];
        }
    }
    println!();
}

// ===========================================================================
// 2. System O: SignatureJepaPredictor + Depth-2 Log-Signatures + Lévy Areas
// ===========================================================================

fn eval_system_o(model: &VJepa2Model, clip1: &PanZoomRotSuite, clip2: &CircularOrbitSuite) {
    let _ = model;
    println!("================================================================================");
    println!("  [2] SYSTEM O: SignatureJepaPredictor & Depth-2 Lyndon Log-Signatures (V-JEPA 2)");
    println!("================================================================================");

    let d_sig = 8usize;
    let dim = clip1.dim;
    let spatial = clip1.spatial;

    // --- 2A. Chirality & Lévy Signed Area Test on Real 24f CW vs CCW Circular Orbit ---
    println!("  2A. Real V-JEPA 2-L Circular Orbit Chirality Test (24f CW vs CCW on img.png):");
    let cw_pools: Vec<Vec<f32>> = (0..clip2.grid_t)
        .map(|t| mean_pool_tokens(&clip2.cw_full_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim))
        .collect();
    let ccw_pools: Vec<Vec<f32>> = (0..clip2.grid_t)
        .map(|t| mean_pool_tokens(&clip2.ccw_full_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim))
        .collect();

    // Shared POD over CW + CCW pooled frames
    let mut both_pools_flat = Vec::with_capacity(2 * clip2.grid_t * dim);
    for v in cw_pools.iter().chain(ccw_pools.iter()) {
        both_pools_flat.extend_from_slice(v);
    }
    let orbit_pod = PodModel::fit(&both_pools_flat, 2 * clip2.grid_t, dim, d_sig);
    let cw_pts: Vec<Vec<f64>> = cw_pools.iter().map(|v| orbit_pod.project_vec(v)).collect();
    let ccw_pts: Vec<Vec<f64>> = ccw_pools.iter().map(|v| orbit_pod.project_vec(v)).collect();
    let cw_refs: Vec<&[f64]> = cw_pts.iter().map(Vec::as_slice).collect();
    let ccw_refs: Vec<&[f64]> = ccw_pts.iter().map(Vec::as_slice).collect();

    let t_sig = Instant::now();
    let sig_cw = PathSignature::from_path(&cw_refs, 2).expect("CW sig");
    let sig_ccw = PathSignature::from_path(&ccw_refs, 2).expect("CCW sig");
    let log_cw = sig_cw.log_signature_depth2().expect("CW logsig");
    let log_ccw = sig_ccw.log_signature_depth2().expect("CCW logsig");
    let sig_ms = t_sig.elapsed().as_secs_f64() * 1000.0;

    // Verify Blelloch parallel_prefix_scan exact parity
    let prefixes_cw = PathSignature::parallel_prefix_scan(&cw_refs, 2).expect("Blelloch scan");
    let scan_err: f64 = prefixes_cw
        .last()
        .unwrap()
        .level2
        .iter()
        .zip(sig_cw.level2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let levy_cos = cosine_f64(&log_cw.levy_area, &log_ccw.levy_area);
    let levy_norm_cw = l2_norm_f64(&log_cw.levy_area);
    let levy_norm_ccw = l2_norm_f64(&log_ccw.levy_area);
    let drift_norm_cw = l2_norm_f64(&log_cw.drift);
    let drift_norm_ccw = l2_norm_f64(&log_ccw.drift);

    // Exact mathematical time-reversal control (reversing CW latent points directly -> cos MUST be -1.0)
    let cw_rev_refs: Vec<&[f64]> = cw_refs.iter().rev().copied().collect();
    let log_cw_rev = PathSignature::from_path(&cw_rev_refs, 2)
        .unwrap()
        .log_signature_depth2()
        .unwrap();
    let rev_cos = cosine_f64(&log_cw.levy_area, &log_cw_rev.levy_area);

    println!(
        "  CW  Lévy area: A(0,1) = {:+.4} | A(0,2) = {:+.4} | A(1,2) = {:+.4} | ||A||_2 = {:.4} | ||drift||_2 = {:.4}",
        log_cw.area(0, 1),
        log_cw.area(0, 2),
        log_cw.area(1, 2),
        levy_norm_cw,
        drift_norm_cw
    );
    println!(
        "  CCW Lévy area: A(0,1) = {:+.4} | A(0,2) = {:+.4} | A(1,2) = {:+.4} | ||A||_2 = {:.4} | ||drift||_2 = {:.4}",
        log_ccw.area(0, 1),
        log_ccw.area(0, 2),
        log_ccw.area(1, 2),
        levy_norm_ccw,
        drift_norm_ccw
    );
    println!(
        "  Cosine(Lévy_CW, Lévy_CCW) = {:+.5} (vs exact time-reversed control = {:+.5}; diff reflects V-JEPA 2 Conv3d+3D-RoPE temporal asymmetry!)",
        levy_cos, rev_cos
    );
    println!(
        "  Blelloch parallel_prefix_scan exact parity max_err = {:.2e} | time = {:.3} ms\n",
        scan_err, sig_ms
    );

    // --- 2B. Standard 16f Pan+Zoom+Rot Forecasting (Causal Sliding Stream + Full-Clip Comparison) ---
    println!("  2B. Standard 16f Pan+Zoom+Rot Forecasting — Causal Sliding Stream (cat.png, ctx=0..5 -> dt=1..3, d={d_sig}, RMS-normalized):");
    run_sig_forecast_comparison(
        &clip1.stream_tokens[..clip1.ctx_t * spatial * dim],
        &clip1.stream_tokens,
        None,
        0.0,
        clip1.ctx_t,
        clip1.fut_t,
        spatial,
        dim,
        d_sig,
        3,
        1e-1,
    );

    println!("  2B'. Standard 16f Pan+Zoom+Rot Forecasting — Full-Clip vs Meta 12L (cat.png, ctx=0..5 -> dt=1..3, d={d_sig}, RMS-normalized):");
    run_sig_forecast_comparison(
        &clip1.ctx_tokens,
        &clip1.full_tokens,
        Some(&clip1.pred12_tokens),
        clip1.pred12_ms,
        clip1.ctx_t,
        clip1.fut_t,
        spatial,
        dim,
        d_sig,
        3,
        1e-1,
    );

    // --- 2C. Single 24f Circular Orbit Forecasting (CW) ---
    println!("  2C. 24f Non-Commuting Circular Orbit Forecasting (img.png CW, ctx=0..8 -> dt=1..4, d={d_sig}, RMS-normalized):");
    run_sig_forecast_comparison(
        &clip2.cw_ctx_tokens,
        &clip2.cw_full_tokens,
        Some(&clip2.cw_pred12_tokens),
        clip2.cw_pred12_ms,
        clip2.ctx_t,
        clip2.fut_t,
        spatial,
        dim,
        d_sig,
        4,
        1e-1,
    );

    // --- 2D. Joint CW + CCW Chirality-Disambiguation Forecasting (RMS-normalized!) ---
    println!("  2D. Joint CW + CCW Ambiguous-Order Forecasting (trained on BOTH CW & CCW context 0..8, RMS-normalized):");
    let mut joint_ctx = Vec::with_capacity(2 * clip2.ctx_t * spatial * dim);
    joint_ctx.extend_from_slice(&clip2.cw_ctx_tokens);
    joint_ctx.extend_from_slice(&clip2.ccw_ctx_tokens);
    let joint_pod = PodModel::fit(&joint_ctx, 2 * clip2.ctx_t * spatial, dim, d_sig);

    let cw_ctx_c = joint_pod.project_batch(&clip2.cw_ctx_tokens, clip2.ctx_t * spatial);
    let ccw_ctx_c = joint_pod.project_batch(&clip2.ccw_ctx_tokens, clip2.ctx_t * spatial);
    let rms_joint = ((cw_ctx_c.iter().chain(ccw_ctx_c.iter()).map(|&v| v * v).sum::<f64>())
        / ((cw_ctx_c.len() + ccw_ctx_c.len()) as f64))
        .sqrt()
        .max(1e-6);
    let cw_ctx_n: Vec<f64> = cw_ctx_c.iter().map(|&v| v / rms_joint).collect();
    let ccw_ctx_n: Vec<f64> = ccw_ctx_c.iter().map(|&v| v / rms_joint).collect();

    // Fit joint 1-step Markov Koopman A [d_sig, d_sig] on pooled (CW + CCW) transitions
    let mut joint_c_x = Vec::new();
    let mut joint_c_y = Vec::new();
    for seq in [&cw_ctx_n, &ccw_ctx_n] {
        for t in 0..(clip2.ctx_t - 1) {
            for p in 0..spatial {
                joint_c_x.extend_from_slice(&seq[(t * spatial + p) * d_sig..(t * spatial + p + 1) * d_sig]);
                joint_c_y.extend_from_slice(&seq[((t + 1) * spatial + p) * d_sig..((t + 1) * spatial + p + 1) * d_sig]);
            }
        }
    }
    let n_joint = 2 * (clip2.ctx_t - 1) * spatial;
    let a_joint = fit_ridge_operator(&joint_c_x, &joint_c_y, n_joint, d_sig, 1e-2);

    // Fit joint SignatureJepaPredictor (both autoregressive h=1 AND direct horizon h=1..4)
    let window = 4usize;
    let mut joint_trajs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(2 * spatial);
    for seq in [&cw_ctx_n, &ccw_ctx_n] {
        for p in 0..spatial {
            let traj: Vec<Vec<f64>> = (0..clip2.ctx_t)
                .map(|t| seq[(t * spatial + p) * d_sig..(t * spatial + p + 1) * d_sig].to_vec())
                .collect();
            joint_trajs.push(traj);
        }
    }
    let t_jsig = Instant::now();
    let sig_joint_direct: Vec<SignatureJepaPredictor> = (1..=clip2.fut_t)
        .map(|h| SignatureJepaPredictor::fit(&joint_trajs, window, h, 1e-1).expect("joint direct sig fit"))
        .collect();
    let jsig_fit_ms = t_jsig.elapsed().as_secs_f64() * 1000.0;

    println!(
        "  Joint SignatureJepaPredictor (direct h=1..4, RMS-normed, feat_dim={}) fit in {:.2} ms",
        sig_joint_direct[0].feature_dim, jsig_fit_ms
    );
    println!(
        "  {:>6} | {:>4} | {:>12} | {:>12} | {:>12} | {:>12} | {:>12}",
        "Orbit", "dt", "Static Pool", "Koop8 Pool", "Sig8Dir Pool", "Koop8 Patch", "Sig8Dir Pat"
    );
    println!("  {}", "-".repeat(86));

    for (name, ctx_toks, full_toks, ctx_n, ctx_c) in [
        ("CW", &clip2.cw_ctx_tokens, &clip2.cw_full_tokens, &cw_ctx_n, &cw_ctx_c),
        ("CCW", &clip2.ccw_ctx_tokens, &clip2.ccw_full_tokens, &ccw_ctx_n, &ccw_ctx_c),
    ] {
        let last_toks = &ctx_toks[(clip2.ctx_t - 1) * spatial * dim..clip2.ctx_t * spatial * dim];
        let last_pool = mean_pool_tokens(last_toks, spatial, dim);

        let mut koop_state: Vec<Vec<f64>> = (0..spatial)
            .map(|p| ctx_n[((clip2.ctx_t - 1) * spatial + p) * d_sig..((clip2.ctx_t - 1) * spatial + p + 1) * d_sig].to_vec())
            .collect();
        let sig_init_wins: Vec<Vec<Vec<f64>>> = (0..spatial)
            .map(|p| {
                ((clip2.ctx_t - window)..clip2.ctx_t)
                    .map(|t| ctx_n[(t * spatial + p) * d_sig..(t * spatial + p + 1) * d_sig].to_vec())
                    .collect()
            })
            .collect();
        let last_c_ref: Vec<Vec<f64>> = (0..spatial)
            .map(|p| ctx_c[((clip2.ctx_t - 1) * spatial + p) * d_sig..((clip2.ctx_t - 1) * spatial + p + 1) * d_sig].to_vec())
            .collect();

        for step in 0..clip2.fut_t {
            let dt = step + 1;
            let true_t = clip2.ctx_t + step;
            let true_slice = &full_toks[true_t * spatial * dim..(true_t + 1) * spatial * dim];
            let true_pool = mean_pool_tokens(true_slice, spatial, dim);

            let mut koop_recon = vec![0.0f32; spatial * dim];
            let mut sig_recon = vec![0.0f32; spatial * dim];

            for p in 0..spatial {
                koop_state[p] = matvec_f64(&a_joint, &koop_state[p], d_sig, d_sig);
                let next_s_n = sig_joint_direct[step].predict_next(&sig_init_wins[p]).expect("sig predict");

                let next_k_raw: Vec<f64> = koop_state[p].iter().map(|&v| v * rms_joint).collect();
                let next_s_raw: Vec<f64> = next_s_n.iter().map(|&v| v * rms_joint).collect();

                let z_last_p = &last_toks[p * dim..(p + 1) * dim];
                let zk = joint_pod.reconstruct_residual(z_last_p, &last_c_ref[p], &next_k_raw);
                let zs = joint_pod.reconstruct_residual(z_last_p, &last_c_ref[p], &next_s_raw);
                koop_recon[p * dim..(p + 1) * dim].copy_from_slice(&zk);
                sig_recon[p * dim..(p + 1) * dim].copy_from_slice(&zs);
            }

            let kp = mean_pool_tokens(&koop_recon, spatial, dim);
            let sp = mean_pool_tokens(&sig_recon, spatial, dim);
            println!(
                "  {:>6} | +{:<3} | {:>12.5} | {:>12.5} | {:>12.5} | {:>12.5} | {:>12.5}",
                name,
                dt,
                cosine_f32(&last_pool, &true_pool),
                cosine_f32(&kp, &true_pool),
                cosine_f32(&sp, &true_pool),
                mean_patch_cosine(&koop_recon, true_slice, spatial, dim),
                mean_patch_cosine(&sig_recon, true_slice, spatial, dim),
            );
        }
    }
    println!();
}

#[allow(clippy::too_many_arguments)]
fn run_sig_forecast_comparison(
    ctx_tokens: &[f32],
    full_tokens: &[f32],
    pred12_tokens: Option<&[f32]>,
    pred12_ms: f64,
    ctx_t: usize,
    fut_t: usize,
    spatial: usize,
    dim: usize,
    d_sig: usize,
    window: usize,
    ridge_lambda: f64,
) {
    let pod8 = PodModel::fit(ctx_tokens, ctx_t * spatial, dim, d_sig);
    let ctx_c8 = pod8.project_batch(ctx_tokens, ctx_t * spatial);
    let (a8, _) = fit_linear_dynamics_and_cov(&ctx_c8, ctx_t, spatial, d_sig, 1e-2);

    // RMS-normalize POD coordinates so level-1 drift & level-2 Lévy areas are both O(1)!
    let rms8 = (ctx_c8.iter().map(|&v| v * v).sum::<f64>() / ctx_c8.len() as f64)
        .sqrt()
        .max(1e-6);
    let ctx_n8: Vec<f64> = ctx_c8.iter().map(|&v| v / rms8).collect();

    let pod32 = PodModel::fit(ctx_tokens, ctx_t * spatial, dim, 32);
    let ctx_c32 = pod32.project_batch(ctx_tokens, ctx_t * spatial);
    let (a32, _) = fit_linear_dynamics_and_cov(&ctx_c32, ctx_t, spatial, 32, 1e-2);

    let trajs: Vec<Vec<Vec<f64>>> = (0..spatial)
        .map(|p| {
            (0..ctx_t)
                .map(|t| ctx_n8[(t * spatial + p) * d_sig..(t * spatial + p + 1) * d_sig].to_vec())
                .collect()
        })
        .collect();

    // Fit autoregressive (h=1) AND direct multi-step (h=dt when ctx_t >= window + dt)
    let t_sfit = Instant::now();
    let sig_ar = SignatureJepaPredictor::fit(&trajs, window, 1, ridge_lambda).expect("sig ar fit");
    let sfit_ms = t_sfit.elapsed().as_secs_f64() * 1000.0;
    let sig_direct: Vec<Option<SignatureJepaPredictor>> = (1..=fut_t)
        .map(|h| {
            if ctx_t >= window + h {
                Some(SignatureJepaPredictor::fit(&trajs, window, h, ridge_lambda).expect("sig dir fit"))
            } else {
                None
            }
        })
        .collect();

    let last_toks = &ctx_tokens[(ctx_t - 1) * spatial * dim..ctx_t * spatial * dim];
    let last_pool = mean_pool_tokens(last_toks, spatial, dim);

    let last_c8: Vec<Vec<f64>> = (0..spatial)
        .map(|p| ctx_c8[((ctx_t - 1) * spatial + p) * d_sig..((ctx_t - 1) * spatial + p + 1) * d_sig].to_vec())
        .collect();
    let last_c32: Vec<Vec<f64>> = (0..spatial)
        .map(|p| ctx_c32[((ctx_t - 1) * spatial + p) * 32..((ctx_t - 1) * spatial + p + 1) * 32].to_vec())
        .collect();

    let mut k8_state = last_c8.clone();
    let mut k32_state = last_c32.clone();
    let init_wins: Vec<Vec<Vec<f64>>> = (0..spatial)
        .map(|p| {
            ((ctx_t - window)..ctx_t)
                .map(|t| ctx_n8[(t * spatial + p) * d_sig..(t * spatial + p + 1) * d_sig].to_vec())
                .collect()
        })
        .collect();
    let mut ar_wins = init_wins.clone();

    let t_sroll = Instant::now();
    let mut sig_ar_roll: Vec<Vec<Vec<f64>>> = Vec::with_capacity(fut_t);
    for _step in 0..fut_t {
        let mut step_c = Vec::with_capacity(spatial);
        for p in 0..spatial {
            let next_n = sig_ar.predict_next(&ar_wins[p]).expect("sig ar predict");
            ar_wins[p].remove(0);
            ar_wins[p].push(next_n.clone());
            step_c.push(next_n.into_iter().map(|v| v * rms8).collect());
        }
        sig_ar_roll.push(step_c);
    }
    let sroll_ms = t_sroll.elapsed().as_secs_f64() * 1000.0;

    if pred12_tokens.is_some() {
        println!(
            "  Latencies: Sig-JEPA fit={:.2} ms, AR rollout={:.2} ms (feat_dim={}) | Meta 12L={:.1} ms ({:.0}x speedup)",
            sfit_ms, sroll_ms, sig_ar.feature_dim, pred12_ms, pred12_ms / sroll_ms.max(1e-6)
        );
    } else {
        println!(
            "  Latencies: Sig-JEPA fit={:.2} ms, AR rollout={:.2} ms (feat_dim={})",
            sfit_ms, sroll_ms, sig_ar.feature_dim
        );
    }
    println!(
        "  {:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "dt", "StaticPool", "Koop8Pool", "Koop32Pool", "SigARPool", "SigDirPool", "12LPool", "Koop8Tok", "SigARTok"
    );
    println!("  {}", "-".repeat(108));

    for step in 0..fut_t {
        let dt = step + 1;
        let true_t = ctx_t + step;
        let true_slice = &full_tokens[true_t * spatial * dim..(true_t + 1) * spatial * dim];
        let true_pool = mean_pool_tokens(true_slice, spatial, dim);

        let mut k8_rec = vec![0.0f32; spatial * dim];
        let mut k32_rec = vec![0.0f32; spatial * dim];
        let mut s_ar_rec = vec![0.0f32; spatial * dim];
        let mut s_dir_rec = vec![0.0f32; spatial * dim];

        for p in 0..spatial {
            k8_state[p] = matvec_f64(&a8, &k8_state[p], d_sig, d_sig);
            k32_state[p] = matvec_f64(&a32, &k32_state[p], 32, 32);
            let z_last_p = &last_toks[p * dim..(p + 1) * dim];
            k8_rec[p * dim..(p + 1) * dim]
                .copy_from_slice(&pod8.reconstruct_residual(z_last_p, &last_c8[p], &k8_state[p]));
            k32_rec[p * dim..(p + 1) * dim]
                .copy_from_slice(&pod32.reconstruct_residual(z_last_p, &last_c32[p], &k32_state[p]));
            s_ar_rec[p * dim..(p + 1) * dim]
                .copy_from_slice(&pod8.reconstruct_residual(z_last_p, &last_c8[p], &sig_ar_roll[step][p]));
            if let Some(ref dir_m) = sig_direct[step] {
                let dn = dir_m.predict_next(&init_wins[p]).expect("sig dir pred");
                let dr: Vec<f64> = dn.into_iter().map(|v| v * rms8).collect();
                s_dir_rec[p * dim..(p + 1) * dim]
                    .copy_from_slice(&pod8.reconstruct_residual(z_last_p, &last_c8[p], &dr));
            }
        }

        let k8_pool = mean_pool_tokens(&k8_rec, spatial, dim);
        let k32_pool = mean_pool_tokens(&k32_rec, spatial, dim);
        let s_ar_pool = mean_pool_tokens(&s_ar_rec, spatial, dim);
        let s_dir_str = if sig_direct[step].is_some() {
            let p = mean_pool_tokens(&s_dir_rec, spatial, dim);
            format!("{:>10.5}", cosine_f32(&p, &true_pool))
        } else {
            format!("{:>10}", "n/a")
        };
        let p12_str = if let Some(p12) = pred12_tokens {
            let sl = &p12[step * spatial * dim..(step + 1) * spatial * dim];
            let pool = mean_pool_tokens(sl, spatial, dim);
            format!("{:>10.5}", cosine_f32(&pool, &true_pool))
        } else {
            format!("{:>10}", "n/a")
        };

        println!(
            "  +{:<3} | {:>10.5} | {:>10.5} | {:>10.5} | {:>10.5} | {} | {} | {:>10.5} | {:>10.5}",
            dt,
            cosine_f32(&last_pool, &true_pool),
            cosine_f32(&k8_pool, &true_pool),
            cosine_f32(&k32_pool, &true_pool),
            cosine_f32(&s_ar_pool, &true_pool),
            s_dir_str,
            p12_str,
            mean_patch_cosine(&k8_rec, true_slice, spatial, dim),
            mean_patch_cosine(&s_ar_rec, true_slice, spatial, dim),
        );
    }
    println!();
}

// ===========================================================================
// 3. System R: GrassmannGeodesicPredictor (Gr(k, 1024)) & Karcher Mean
// ===========================================================================

fn eval_system_r(clip1: &PanZoomRotSuite, clip2: &CircularOrbitSuite) {
    println!("================================================================================");
    println!("  [3] SYSTEM R: GrassmannGeodesicPredictor (Gr(k, 1024)) on V-JEPA 2-L Patches");
    println!("================================================================================");

    let dim = clip1.dim;
    let spatial = clip1.spatial;
    let ctx_t = clip1.ctx_t;
    let fut_t = clip1.fut_t;

    // Evaluate System R on BOTH:
    //  (A) Boundary-free causal sliding-window 16f cat.png stream (no bidirectional right-edge jump!)
    //  (B) Full-clip 16f cat.png vs Meta's real 12L Predictor (exposing bidirectional edge shift!)
    let stream_ctx = &clip1.stream_tokens[..ctx_t * spatial * dim];
    let pod32_sw = PodModel::fit(stream_ctx, ctx_t * spatial, dim, 32);
    let ctx_c32_sw = pod32_sw.project_batch(stream_ctx, ctx_t * spatial);
    let (a32_sw, _) = fit_linear_dynamics_and_cov(&ctx_c32_sw, ctx_t, spatial, 32, 1e-2);
    let last_sw_toks = &clip1.stream_tokens[(ctx_t - 1) * spatial * dim..ctx_t * spatial * dim];
    let last_c32_sw: Vec<Vec<f64>> = (0..spatial)
        .map(|p| ctx_c32_sw[((ctx_t - 1) * spatial + p) * 32..((ctx_t - 1) * spatial + p + 1) * 32].to_vec())
        .collect();
    let mut k32_sw_state = last_c32_sw.clone();
    let mut koop_sw_future = Vec::with_capacity(fut_t);
    for _step in 0..fut_t {
        let mut frame_toks = vec![0.0f32; spatial * dim];
        for p in 0..spatial {
            k32_sw_state[p] = matvec_f64(&a32_sw, &k32_sw_state[p], 32, 32);
            let zp = pod32_sw.reconstruct_residual(&last_sw_toks[p * dim..(p + 1) * dim], &last_c32_sw[p], &k32_sw_state[p]);
            frame_toks[p * dim..(p + 1) * dim].copy_from_slice(&zp);
        }
        koop_sw_future.push(frame_toks);
    }

    println!("  [3A] Boundary-Free Causal Sliding-Window Stream (16f cat.png, ctx=0..5 -> dt=1..3):");
    for &k in &[4usize, 8, 16] {
        let ctx_subs: Vec<GrassmannSubspace> = (0..ctx_t)
            .map(|t| extract_top_k_subspace(&clip1.stream_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim, k))
            .collect();
        let true_fut_subs: Vec<GrassmannSubspace> = (0..fut_t)
            .map(|s| {
                let t = ctx_t + s;
                extract_top_k_subspace(&clip1.stream_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim, k)
            })
            .collect();
        let koop_fut_subs: Vec<GrassmannSubspace> = (0..fut_t)
            .map(|s| extract_top_k_subspace(&koop_sw_future[s], spatial, dim, k))
            .collect();

        let t_km = Instant::now();
        let km = karcher_mean(&ctx_subs, 30, 1e-10).expect("karcher_mean");
        let km_ms = t_km.elapsed().as_secs_f64() * 1000.0;
        let mut avg_tan = vec![0.0f64; dim * k];
        let mut mean_gdist = 0.0f64;
        for u in &ctx_subs {
            let lv = km.log_map(u).expect("km log_map");
            for (a, b) in avg_tan.iter_mut().zip(lv.iter()) {
                *a += b / ctx_subs.len() as f64;
            }
            mean_gdist += km.geodesic_distance(u).expect("gdist") / ctx_subs.len() as f64;
        }
        let km_grad_norm = l2_norm_f64(&avg_tan);

        let t_gp = Instant::now();
        let mut gp_ema = GrassmannGeodesicPredictor::new(dim, k, 0.5).expect("gp_ema");
        for u in &ctx_subs {
            gp_ema.observe(u).expect("gp observe");
        }
        let gp_ema_preds: Vec<GrassmannSubspace> = (1..=fut_t)
            .map(|dt| gp_ema.predict(dt as f64).expect("gp predict"))
            .collect();
        let gp_ms = t_gp.elapsed().as_secs_f64() * 1000.0;

        let mut gp_inst = GrassmannGeodesicPredictor::new(dim, k, 1.0).expect("gp_inst");
        for u in &ctx_subs {
            gp_inst.observe(u).expect("gp_inst observe");
        }
        let gp_inst_preds: Vec<GrassmannSubspace> = (1..=fut_t)
            .map(|dt| gp_inst.predict(dt as f64).expect("gp_inst predict"))
            .collect();

        println!(
            "  --- Gr({k}, {dim}) Causal Stream | karcher_mean: {:.2} ms (||grad||={:.2e}, gdist={:.4}) | GeodesicPred: {:.2} ms ---",
            km_ms, km_grad_norm, mean_gdist, gp_ms
        );
        println!(
            "  {:>4} | {:>12} | {:>11} | {:>11} | {:>11} | {:>11} | {:>11}",
            "dt", "Method", "Chordal", "GeodDist", "MeanAng(dg)", "MaxAng(dg)", "ProjTokCos"
        );
        println!("  {}", "-".repeat(88));
        let static_sub = &ctx_subs[ctx_t - 1];
        for s in 0..fut_t {
            let dt = s + 1;
            let true_t = ctx_t + s;
            let true_toks = &clip1.stream_tokens[true_t * spatial * dim..(true_t + 1) * spatial * dim];
            let true_sub = &true_fut_subs[s];
            for (name, cand) in [
                ("Static U_t", static_sub),
                ("Grassm(a=.5)", &gp_ema_preds[s]),
                ("Grassm(a=1.)", &gp_inst_preds[s]),
                ("Koopman-32", &koop_fut_subs[s]),
                ("Oracle U_tru", true_sub),
            ] {
                let angles = cand.principal_angles(true_sub).expect("angles");
                let mean_deg = angles.iter().sum::<f64>() / k as f64 * (180.0 / PI);
                let max_deg = angles.last().copied().unwrap_or(0.0) * (180.0 / PI);
                let chordal = cand.chordal_distance(true_sub).expect("chordal");
                let geod = cand.geodesic_distance(true_sub).expect("geod");
                let proj_cos = projected_token_reconstruction_cosine(cand, true_toks, spatial, dim);
                println!(
                    "  +{:<3} | {:<12} | {:>11.5} | {:>11.5} | {:>11.3} | {:>11.3} | {:>11.5}",
                    dt, name, chordal, geod, mean_deg, max_deg, proj_cos
                );
            }
            if s + 1 < fut_t {
                println!("  {}", "-".repeat(88));
            }
        }
        println!();
    }

    // [3B] Full-clip comparison against Meta 12L Predictor (k=8) to compare directly with 12L predictor!
    println!("  [3B] Direct Comparison vs Meta 12L Predictor on Full-Clip Bidirectional V-JEPA 2 (Gr(8, 1024)):");
    let pod32 = PodModel::fit(&clip1.ctx_tokens, ctx_t * spatial, dim, 32);
    let ctx_c32 = pod32.project_batch(&clip1.ctx_tokens, ctx_t * spatial);
    let (a32, _) = fit_linear_dynamics_and_cov(&ctx_c32, ctx_t, spatial, 32, 1e-2);
    let last_ctx_toks = &clip1.ctx_tokens[(ctx_t - 1) * spatial * dim..ctx_t * spatial * dim];
    let last_c32: Vec<Vec<f64>> = (0..spatial)
        .map(|p| ctx_c32[((ctx_t - 1) * spatial + p) * 32..((ctx_t - 1) * spatial + p + 1) * 32].to_vec())
        .collect();
    let mut k32_state = last_c32.clone();
    let mut koop_future_toks = Vec::with_capacity(fut_t);
    for _step in 0..fut_t {
        let mut frame_toks = vec![0.0f32; spatial * dim];
        for p in 0..spatial {
            k32_state[p] = matvec_f64(&a32, &k32_state[p], 32, 32);
            let zp = pod32.reconstruct_residual(&last_ctx_toks[p * dim..(p + 1) * dim], &last_c32[p], &k32_state[p]);
            frame_toks[p * dim..(p + 1) * dim].copy_from_slice(&zp);
        }
        koop_future_toks.push(frame_toks);
    }

    {
        let k = 8usize;
        let ctx_subs: Vec<GrassmannSubspace> = (0..ctx_t)
            .map(|t| extract_top_k_subspace(&clip1.ctx_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim, k))
            .collect();
        let true_fut_subs: Vec<GrassmannSubspace> = (0..fut_t)
            .map(|s| {
                let t = ctx_t + s;
                extract_top_k_subspace(&clip1.full_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim, k)
            })
            .collect();
        let koop_fut_subs: Vec<GrassmannSubspace> = (0..fut_t)
            .map(|s| extract_top_k_subspace(&koop_future_toks[s], spatial, dim, k))
            .collect();
        let pred12_fut_subs: Vec<GrassmannSubspace> = (0..fut_t)
            .map(|s| extract_top_k_subspace(&clip1.pred12_tokens[s * spatial * dim..(s + 1) * spatial * dim], spatial, dim, k))
            .collect();

        let mut gp_ema = GrassmannGeodesicPredictor::new(dim, k, 0.5).expect("gp_ema");
        for u in &ctx_subs {
            gp_ema.observe(u).expect("gp observe");
        }
        let gp_ema_preds: Vec<GrassmannSubspace> = (1..=fut_t)
            .map(|dt| gp_ema.predict(dt as f64).expect("gp predict"))
            .collect();

        println!(
            "  {:>4} | {:>12} | {:>11} | {:>11} | {:>11} | {:>11}",
            "dt", "Method", "Chordal", "GeodDist", "MeanAng(dg)", "ProjTokCos"
        );
        println!("  {}", "-".repeat(74));
        let static_sub = &ctx_subs[ctx_t - 1];
        for s in 0..fut_t {
            let dt = s + 1;
            let true_t = ctx_t + s;
            let true_toks = &clip1.full_tokens[true_t * spatial * dim..(true_t + 1) * spatial * dim];
            let true_sub = &true_fut_subs[s];
            for (name, cand) in [
                ("Static U_t", static_sub),
                ("Grassm(a=.5)", &gp_ema_preds[s]),
                ("Koopman-32", &koop_fut_subs[s]),
                ("Meta 12L", &pred12_fut_subs[s]),
                ("Oracle U_tru", true_sub),
            ] {
                let angles = cand.principal_angles(true_sub).expect("angles");
                let mean_deg = angles.iter().sum::<f64>() / k as f64 * (180.0 / PI);
                let chordal = cand.chordal_distance(true_sub).expect("chordal");
                let geod = cand.geodesic_distance(true_sub).expect("geod");
                let proj_cos = projected_token_reconstruction_cosine(cand, true_toks, spatial, dim);
                println!(
                    "  +{:<3} | {:<12} | {:>11.5} | {:>11.5} | {:>11.3} | {:>11.5}",
                    dt, name, chordal, geod, mean_deg, proj_cos
                );
            }
            if s + 1 < fut_t {
                println!("  {}", "-".repeat(74));
            }
        }
        println!();
    }

    // [3C] Interior-only 24f CW orbit (t=1..8 -> t=8..11, skipping t=0 and t=11 edge tokens!)
    {
        let k = 8usize;
        let interior_subs: Vec<GrassmannSubspace> = (1..11)
            .map(|t| extract_top_k_subspace(&clip2.cw_full_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim, k))
            .collect();
        let mut gp = GrassmannGeodesicPredictor::new(dim, k, 0.5).expect("gp orbit");
        for u in &interior_subs[..7] {
            gp.observe(u).expect("gp orbit obs");
        }
        println!("  [3C] Interior-Consistent Gr(8, 1024) on 24f img.png CW Orbit (t=1..8 -> t=8,9,10):");
        println!(
            "  {:>4} | {:>13} | {:>13} | {:>13} | {:>13}",
            "dt", "Static Chord", "Grassm Chord", "Static RecCos", "Grassm RecCos"
        );
        println!("  {}", "-".repeat(66));
        let static_sub = &interior_subs[6]; // t = 7
        for s in 0..3 {
            let dt = s + 1;
            let true_t = 8 + s;
            let true_toks = &clip2.cw_full_tokens[true_t * spatial * dim..(true_t + 1) * spatial * dim];
            let true_sub = &interior_subs[7 + s];
            let pred_sub = gp.predict(dt as f64).expect("gp orbit pred");
            println!(
                "  +{:<3} | {:>13.5} | {:>13.5} | {:>13.5} | {:>13.5}",
                dt,
                static_sub.chordal_distance(true_sub).unwrap(),
                pred_sub.chordal_distance(true_sub).unwrap(),
                projected_token_reconstruction_cosine(static_sub, true_toks, spatial, dim),
                projected_token_reconstruction_cosine(&pred_sub, true_toks, spatial, dim),
            );
        }
        println!();
    }
}

// ===========================================================================
// 5. System P: TensorTrainMatrix (TT-SVD & 2-Site DMRG) on Real V-JEPA 2-L
// ===========================================================================

fn eval_system_p(model: &VJepa2Model, cat_img: &RgbImage) {
    println!("================================================================================");
    println!("  [5] SYSTEM P: TensorTrainMatrix (TT-SVD & 2-Site DMRG) on V-JEPA 2-L 1024x1024");
    println!("================================================================================");

    let img_size = model.config.image_size;
    let dim = model.config.hidden_size;
    let cfg = PreprocessConfig::imagenet();
    let mut frame = resize_center_crop_chw(cat_img, img_size);
    normalize(&mut frame, 3, img_size, img_size, &cfg.mean, &cfg.std);
    let mut video = Vec::with_capacity(2 * frame.len());
    video.extend_from_slice(&frame);
    video.extend_from_slice(&frame);

    // Capture exact real activations entering Layer 0 and Layer 12 q_proj & o_proj!
    let (mut tokens, grid_t, grid_h, grid_w) = model.patch_embed.forward(&video, 2, img_size, img_size);
    let seq_len = grid_t * grid_h * grid_w; // 256 tokens
    let positions = make_grid_pos(0, grid_t, grid_h, grid_w);

    let mut x_l0_q = Vec::new();
    let mut x_l0_o = Vec::new();
    let mut x_l12_q = Vec::new();
    let mut x_l12_o = Vec::new();

    for layer_idx in 0..=12 {
        let blk = &model.blocks[layer_idx];
        let mut normed = tokens.clone();
        for t in 0..seq_len {
            blk.norm1.forward(&mut normed[t * dim..(t + 1) * dim]);
        }
        if layer_idx == 0 {
            x_l0_q = normed.clone();
            x_l0_o = compute_attn_pre_proj(&blk.attn, &normed, seq_len, &model.rope, &positions);
        } else if layer_idx == 12 {
            x_l12_q = normed.clone();
            x_l12_o = compute_attn_pre_proj(&blk.attn, &normed, seq_len, &model.rope, &positions);
        }
        if layer_idx < 12 {
            blk.forward(&mut tokens, seq_len, dim, Some((&model.rope, &positions)));
        }
    }

    // Extract real 1024 x 1024 weights
    let get_q_weights = |layer: usize| -> Vec<f32> {
        match &model.blocks[layer].attn.qkv {
            JepaQkvProj::Split { query, .. } => query.to_f32_weights_and_bias().0,
            JepaQkvProj::Fused(_) => panic!("expected split QKV in VJepa2Model"),
        }
    };
    let get_o_weights = |layer: usize| -> Vec<f32> {
        model.blocks[layer].attn.proj.to_f32_weights_and_bias().0
    };

    let targets: [(&str, Vec<f32>, &[f32]); 4] = [
        ("L0.q_proj", get_q_weights(0), &x_l0_q),
        ("L0.o_proj", get_o_weights(0), &x_l0_o),
        ("L12.q_proj", get_q_weights(12), &x_l12_q),
        ("L12.o_proj", get_o_weights(12), &x_l12_o),
    ];

    // Check matrix spectral structure (effective rank & top-64 matrix SVD energy) for scientific transparency
    println!("  Matrix Spectral Diagnostics (exact 2D SVD energy capture of real 1024x1024 weights):");
    for (name, w, _) in &targets {
        let (eff_rank, e64, e128) = matrix_spectral_diagnostics(w, dim);
        println!(
            "    {:<12}: stable_eff_rank = {:>6.1} | top-64 SVD energy = {:>5.1}% | top-128 SVD energy = {:>5.1}%",
            name,
            eff_rank,
            e64 * 100.0,
            e128 * 100.0
        );
    }
    println!();

    // Test BOTH factorizations: [4,4,4,4,4]x[4,4,4,4,4] and [8,8,16]x[8,8,16]
    let factorizations: [(&str, Vec<usize>); 2] = [
        ("[4,4,4,4,4]", vec![4, 4, 4, 4, 4]),
        ("[8,8,16]", vec![8, 8, 16]),
    ];

    // Evaluate activation output cosine on 64 real tokens for crisp speed
    let eval_batch = 64usize;
    println!(
        "  {:<11} | {:<11} | {:>4} | {:<20} | {:>8} | {:>9} | {:>10} | {:>10} | {:>8}",
        "Layer", "Modes", "Rmax", "TT Ranks", "CompRat", "W_RelErr", "ActOutCos", "TT-SVD ms", "Fwd64 ms"
    );
    println!("  {}", "-".repeat(110));

    for (mode_label, modes) in &factorizations {
        for (layer_name, w, x_act) in &targets {
            let x_eval = &x_act[..eval_batch * dim];
            let mut y_ref = vec![0.0f32; eval_batch * dim];
            sgemm_nt(eval_batch, dim, dim, 1.0, x_eval, dim, w, dim, 0.0, &mut y_ref, dim);
            let w_norm_sq: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum();

            for &max_rank in &[8usize, 16, 32, 64] {
                let t_svd = Instant::now();
                let tt = TensorTrainMatrix::from_dense_tt_svd(w, modes, modes, max_rank, 0.0)
                    .expect("TT-SVD failed");
                let svd_ms = t_svd.elapsed().as_secs_f64() * 1000.0;

                let w_recon = tt.to_dense();
                let err_sq: f64 = w
                    .iter()
                    .zip(w_recon.iter())
                    .map(|(&a, &b)| ((a - b) as f64).powi(2))
                    .sum();
                let rel_err = (err_sq / w_norm_sq.max(1e-12)).sqrt();

                let t_fwd = Instant::now();
                let y_tt = tt.forward_batch(x_eval, eval_batch).expect("TT forward");
                let fwd_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;
                let act_cos = mean_patch_cosine(&y_tt, &y_ref, eval_batch, dim);

                let ranks_str = format!("{:?}", tt.ranks());
                println!(
                    "  {:<11} | {:<11} | {:>4} | {:<20} | {:>7.2}x | {:>9.5} | {:>10.5} | {:>10.1} | {:>8.2}",
                    layer_name,
                    mode_label,
                    max_rank,
                    ranks_str,
                    tt.compression_ratio(),
                    rel_err,
                    act_cos,
                    svd_ms,
                    fwd_ms
                );
            }
        }
    }

    // --- 5B. 2-Site DMRG Adaptive-Rank Distillation Sweep on L0.q_proj ---
    println!("\n  5B. White 2-Site DMRG Adaptive-Rank Distillation on Real L0.q_proj Activations:");
    let modes5 = [4usize, 4, 4, 4, 4];
    let w_l0q = &targets[0].1;
    let train_b = 32usize;
    let test_b = 64usize;
    let x_train = &x_l0_q[..train_b * dim];
    let x_test = &x_l0_q[train_b * dim..(train_b + test_b) * dim];

    let mut y_train_ref = vec![0.0f32; train_b * dim];
    sgemm_nt(train_b, dim, dim, 1.0, x_train, dim, w_l0q, dim, 0.0, &mut y_train_ref, dim);
    let mut y_test_ref = vec![0.0f32; test_b * dim];
    sgemm_nt(test_b, dim, dim, 1.0, x_test, dim, w_l0q, dim, 0.0, &mut y_test_ref, dim);

    // Start from rank-4 TT-SVD cores of L0.q_proj
    let mut tt_dmrg = TensorTrainMatrix::from_dense_tt_svd(w_l0q, &modes5, &modes5, 4, 0.0)
        .expect("initial rank-4 TT-SVD");

    let eval_tt = |tt: &TensorTrainMatrix| -> (f64, f64, f64) {
        let yt = tt.forward_batch(x_train, train_b).unwrap();
        let ye = tt.forward_batch(x_test, test_b).unwrap();
        let mse: f64 = yt
            .iter()
            .zip(y_train_ref.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / (train_b * dim) as f64;
        let cos_tr = mean_patch_cosine(&yt, &y_train_ref, train_b, dim);
        let cos_te = mean_patch_cosine(&ye, &y_test_ref, test_b, dim);
        (mse, cos_tr, cos_te)
    };

    let (init_mse, init_tr_cos, init_te_cos) = eval_tt(&tt_dmrg);
    println!(
        "  Init (rank-4 TT-SVD): ranks={:?}, params={} ({:.1}x comp), train_mse={:.6}, train_cos={:.5}, test_cos={:.5}",
        tt_dmrg.ranks(),
        tt_dmrg.param_count(),
        tt_dmrg.compression_ratio(),
        init_mse,
        init_tr_cos,
        init_te_cos
    );

    // Compute input energy scale for safe learning rate calibration
    let x_rms_sq: f64 = x_train.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / train_b as f64;
    let base_lr = (0.35 / x_rms_sq.max(1.0)) as f32;

    println!(
        "  {:>5} | {:>4} | {:<20} | {:>7} | {:>7} | {:>10} | {:>9} | {:>9} | {:>9}",
        "Sweep", "Site", "Ranks", "Params", "Comp", "TrainMSE", "TrainCos", "TestCos", "GradNorm"
    );
    println!("  {}", "-".repeat(102));

    let t_dmrg = Instant::now();
    let sweep_order = [0usize, 1, 2, 3, 2, 1, 0];
    for sweep in 1..=2 {
        for &site in &sweep_order {
            let y_pred = tt_dmrg.forward_batch(x_train, train_b).unwrap();
            let scale = 1.0_f32 / (train_b as f32);
            let dy: Vec<f32> = y_pred
                .iter()
                .zip(y_train_ref.iter())
                .map(|(&p, &t)| (p - t) * scale)
                .collect();

            // Adaptive backtracking guard so step never overshoots
            let mut lr_try = base_lr;
            let prev_tt = tt_dmrg.clone();
            let prev_mse = eval_tt(&prev_tt).0;
            let mut chosen_stats = None;
            for _bt in 0..4 {
                let mut cand = prev_tt.clone();
                let st = cand
                    .dmrg_two_site_step(site, x_train, &dy, train_b, lr_try, 16, 0.04)
                    .expect("dmrg step");
                let new_mse = eval_tt(&cand).0;
                if new_mse <= prev_mse * 1.005 || _bt == 3 {
                    tt_dmrg = cand;
                    chosen_stats = Some(st);
                    break;
                }
                lr_try *= 0.35;
            }
            let st = chosen_stats.unwrap();
            let (mse, ctr, cte) = eval_tt(&tt_dmrg);
            println!(
                "  {:>5} | {:>4} | {:<20} | {:>7} | {:>6.1}x | {:>10.6} | {:>9.5} | {:>9.5} | {:>9.4}",
                sweep,
                site,
                format!("{:?}", tt_dmrg.ranks()),
                tt_dmrg.param_count(),
                tt_dmrg.compression_ratio(),
                mse,
                ctr,
                cte,
                st.grad_norm
            );
        }
    }
    println!(
        "  2-Site DMRG total time = {:.2} s (2 full back-and-forth sweeps = 14 two-site SVD updates)\n",
        t_dmrg.elapsed().as_secs_f64()
    );
}

// ===========================================================================
// 6. System T: align_dynamics_sylvester Cross-Model Koopman Alignment
// ===========================================================================

fn eval_system_t(clip2: &CircularOrbitSuite) {
    println!("================================================================================");
    println!("  [6] SYSTEM T: align_dynamics_sylvester Cross-Model Koopman Alignment (V-JEPA 2)");
    println!("================================================================================");

    let grid_t = clip2.grid_t; // 12 tubelets
    let spatial = clip2.spatial;
    let dim = clip2.dim;
    let d_tgt = 24usize;
    let d_src = 12usize;

    // Teacher representation: Full FP32 V-JEPA 2-L tokens projected to rank-24 POD
    let tgt_pod = PodModel::fit(&clip2.cw_full_tokens, grid_t * spatial, dim, d_tgt);
    let tgt_patch_c = tgt_pod.project_batch(&clip2.cw_full_tokens, grid_t * spatial);
    let (k_tgt, _) = fit_linear_dynamics_and_cov(&tgt_patch_c, grid_t, spatial, d_tgt, 1e-2);

    // Student representation: 4x channel-downsampled (1024 -> 256) + 4-bit uniformly quantized tokens
    // projected to an independent rank-12 POD coordinate system!
    let student_dim = dim / 4; // 256
    let mut student_raw = vec![0.0f32; grid_t * spatial * student_dim];
    for tok in 0..(grid_t * spatial) {
        let src_row = &clip2.cw_full_tokens[tok * dim..(tok + 1) * dim];
        let dst_row = &mut student_raw[tok * student_dim..(tok + 1) * student_dim];
        let mut max_abs = 0.0f32;
        for c in 0..student_dim {
            let avg = 0.25 * (src_row[4 * c] + src_row[4 * c + 1] + src_row[4 * c + 2] + src_row[4 * c + 3]);
            dst_row[c] = avg;
            max_abs = max_abs.max(avg.abs());
        }
        // 4-bit symmetric uniform quantization (levels -7..=7)
        let q_scale = (max_abs / 7.0).max(1e-6);
        for v in dst_row.iter_mut() {
            let q = (*v / q_scale).round().clamp(-7.0, 7.0);
            *v = q * q_scale;
        }
    }

    let src_pod = PodModel::fit(&student_raw, grid_t * spatial, student_dim, d_src);
    let src_patch_c = src_pod.project_batch(&student_raw, grid_t * spatial);
    let (k_src, _) = fit_linear_dynamics_and_cov(&src_patch_c, grid_t, spatial, d_src, 1e-2);

    // Pooled frame latent trajectories in teacher R^24 and student R^12 spaces
    let tgt_frame_c: Vec<Vec<f64>> = (0..grid_t)
        .map(|t| {
            let mut mean = vec![0.0f64; d_tgt];
            for p in 0..spatial {
                for j in 0..d_tgt {
                    mean[j] += tgt_patch_c[(t * spatial + p) * d_tgt + j] / spatial as f64;
                }
            }
            mean
        })
        .collect();
    let src_frame_c: Vec<Vec<f64>> = (0..grid_t)
        .map(|t| {
            let mut mean = vec![0.0f64; d_src];
            for p in 0..spatial {
                for j in 0..d_src {
                    mean[j] += src_patch_c[(t * spatial + p) * d_src + j] / spatial as f64;
                }
            }
            mean
        })
        .collect();

    // Full-space reference pooled frames
    let tgt_frame_full: Vec<Vec<f32>> = (0..grid_t)
        .map(|t| mean_pool_tokens(&clip2.cw_full_tokens[t * spatial * dim..(t + 1) * spatial * dim], spatial, dim))
        .collect();

    println!(
        "  Teacher: FP32 V-JEPA 2-L (d_tgt={d_tgt} POD) | Student: 4x channel-pooled + 4-bit quant (d_src={d_src} POD)"
    );
    println!("  Unlabeled Koopman dynamics K_tgt (24x24) & K_src (12x12) + sparse paired anchor frames (t=0..n_anc)\n");
    println!(
        "  {:>5} | {:<24} | {:>12} | {:>12} | {:>12} | {:>12} | {:>8}",
        "N_anc", "Method", "HeldPOD Cos", "Held1024 Cos", "PatchPOD Cos", "IntertwErr", "Time ms"
    );
    println!("  {}", "-".repeat(100));

    for &n_anc in &[4usize, 5, 6] {
        let mut anc_src = Vec::with_capacity(n_anc * d_src);
        let mut anc_tgt = Vec::with_capacity(n_anc * d_tgt);
        for t in 0..n_anc {
            anc_src.extend_from_slice(&src_frame_c[t]);
            anc_tgt.extend_from_slice(&tgt_frame_c[t]);
        }

        // 1. Sylvester dynamics alignment (lambda = 0.1, 1.0, 10.0)
        for &lam in &[0.1_f64, 1.0, 10.0] {
            let t0 = Instant::now();
            let t_mat = align_dynamics_sylvester(
                &k_src, d_src, &k_tgt, d_tgt, &anc_src, &anc_tgt, n_anc, lam,
            )
            .expect("align_dynamics_sylvester failed");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (pod_cos, full_cos, patch_cos, intertw) = eval_alignment_map(
                &t_mat,
                &k_src,
                &k_tgt,
                d_src,
                d_tgt,
                &src_frame_c,
                &tgt_frame_c,
                &src_patch_c,
                &tgt_patch_c,
                &tgt_frame_full,
                &tgt_pod,
                n_anc,
                grid_t,
                spatial,
            );
            println!(
                "  {:>5} | {:<24} | {:>12.5} | {:>12.5} | {:>12.5} | {:>12.5} | {:>8.2}",
                n_anc,
                format!("Sylvester (lam={lam})"),
                pod_cos,
                full_cos,
                patch_cos,
                intertw,
                ms
            );
        }

        // 2. Naive Ridge anchor regression (ignoring dynamics)
        let t_r = Instant::now();
        let t_ridge = fit_ridge_rect(&anc_src, &anc_tgt, n_anc, d_src, d_tgt, 1e-2);
        let ms_r = t_r.elapsed().as_secs_f64() * 1000.0;
        let (pod_cos, full_cos, patch_cos, intertw) = eval_alignment_map(
            &t_ridge,
            &k_src,
            &k_tgt,
            d_src,
            d_tgt,
            &src_frame_c,
            &tgt_frame_c,
            &src_patch_c,
            &tgt_patch_c,
            &tgt_frame_full,
            &tgt_pod,
            n_anc,
            grid_t,
            spatial,
        );
        println!(
            "  {:>5} | {:<24} | {:>12.5} | {:>12.5} | {:>12.5} | {:>12.5} | {:>8.2}",
            n_anc, "Naive Ridge (no dyn)", pod_cos, full_cos, patch_cos, intertw, ms_r
        );

        // 3. Naive Orthogonal Procrustes (ignoring dynamics)
        let t_p = Instant::now();
        let t_proc = fit_scaled_procrustes(&anc_src, &anc_tgt, n_anc, d_src, d_tgt);
        let ms_p = t_p.elapsed().as_secs_f64() * 1000.0;
        let (pod_cos, full_cos, patch_cos, intertw) = eval_alignment_map(
            &t_proc,
            &k_src,
            &k_tgt,
            d_src,
            d_tgt,
            &src_frame_c,
            &tgt_frame_c,
            &src_patch_c,
            &tgt_patch_c,
            &tgt_frame_full,
            &tgt_pod,
            n_anc,
            grid_t,
            spatial,
        );
        println!(
            "  {:>5} | {:<24} | {:>12.5} | {:>12.5} | {:>12.5} | {:>12.5} | {:>8.2}",
            n_anc, "Naive Procrustes(no dyn)", pod_cos, full_cos, patch_cos, intertw, ms_p
        );
        if n_anc < 6 {
            println!("  {}", "-".repeat(100));
        }
    }

    // Also test the strictly causal regime (K_tgt, K_src fit ONLY on t=0..8, anchors = 5 frames from t=0..5,
    // evaluated on unseen future t=8..12!)
    println!("\n  Strictly Causal Generalization Check (K_src, K_tgt fit ONLY on t=0..8, tested on unseen t=8..12):");
    let (k_tgt_c, _) = fit_linear_dynamics_and_cov(&tgt_patch_c[..8 * spatial * d_tgt], 8, spatial, d_tgt, 1e-2);
    let (k_src_c, _) = fit_linear_dynamics_and_cov(&src_patch_c[..8 * spatial * d_src], 8, spatial, d_src, 1e-2);
    let n_anc = 5usize;
    let mut anc_src = Vec::with_capacity(n_anc * d_src);
    let mut anc_tgt = Vec::with_capacity(n_anc * d_tgt);
    for t in 0..n_anc {
        anc_src.extend_from_slice(&src_frame_c[t]);
        anc_tgt.extend_from_slice(&tgt_frame_c[t]);
    }
    let t_sylv_c = align_dynamics_sylvester(&k_src_c, d_src, &k_tgt_c, d_tgt, &anc_src, &anc_tgt, n_anc, 1.0).unwrap();
    let t_ridge_c = fit_ridge_rect(&anc_src, &anc_tgt, n_anc, d_src, d_tgt, 1e-2);
    let t_proc_c = fit_scaled_procrustes(&anc_src, &anc_tgt, n_anc, d_src, d_tgt);
    for (name, tm) in [
        ("Sylvester (causal, lam=1)", &t_sylv_c),
        ("Naive Ridge (causal)", &t_ridge_c),
        ("Naive Procrustes (causal)", &t_proc_c),
    ] {
        let (pod_cos, full_cos, patch_cos, intertw) = eval_alignment_map(
            tm, &k_src_c, &k_tgt_c, d_src, d_tgt, &src_frame_c, &tgt_frame_c,
            &src_patch_c, &tgt_patch_c, &tgt_frame_full, &tgt_pod, 8, grid_t, spatial,
        );
        println!(
            "    {:<26}: Unseen t=8..12 POD Cos = {:.5} | Full-1024 Cos = {:.5} | Patch POD Cos = {:.5} | IntertwErr = {:.5}",
            name, pod_cos, full_cos, patch_cos, intertw
        );
    }
    println!();
}

#[allow(clippy::too_many_arguments)]
fn eval_alignment_map(
    t_mat: &[f64],
    k_src: &[f64],
    k_tgt: &[f64],
    d_src: usize,
    d_tgt: usize,
    src_frame_c: &[Vec<f64>],
    tgt_frame_c: &[Vec<f64>],
    src_patch_c: &[f64],
    tgt_patch_c: &[f64],
    tgt_frame_full: &[Vec<f32>],
    tgt_pod: &PodModel,
    eval_start: usize,
    grid_t: usize,
    spatial: usize,
) -> (f64, f64, f64, f64) {
    let mut pod_cos_sum = 0.0f64;
    let mut full_cos_sum = 0.0f64;
    let mut patch_cos_sum = 0.0f64;
    let mut n_frames = 0usize;
    let mut n_patches = 0usize;

    for t in eval_start..grid_t {
        let pred_c = matvec_f64(t_mat, &src_frame_c[t], d_tgt, d_src);
        pod_cos_sum += cosine_f64(&pred_c, &tgt_frame_c[t]);
        let pred_full = tgt_pod.reconstruct(&pred_c);
        full_cos_sum += cosine_f32(&pred_full, &tgt_frame_full[t]);
        n_frames += 1;

        for p in 0..spatial {
            let xs = &src_patch_c[(t * spatial + p) * d_src..(t * spatial + p + 1) * d_src];
            let xt = &tgt_patch_c[(t * spatial + p) * d_tgt..(t * spatial + p + 1) * d_tgt];
            let pred_p = matvec_f64(t_mat, xs, d_tgt, d_src);
            patch_cos_sum += cosine_f64(&pred_p, xt);
            n_patches += 1;
        }
    }

    // Relative intertwining residual ||K_tgt T - T K_src||_F / ||K_tgt T||_F
    let kt_t = matmul_f64(k_tgt, t_mat, d_tgt, d_tgt, d_src);
    let t_ks = matmul_f64(t_mat, k_src, d_tgt, d_src, d_src);
    let diff = l2_diff(&kt_t, &t_ks);
    let denom = l2_norm_f64(&kt_t).max(1e-12);
    (
        pod_cos_sum / n_frames.max(1) as f64,
        full_cos_sum / n_frames.max(1) as f64,
        patch_cos_sum / n_patches.max(1) as f64,
        diff / denom,
    )
}

// ===========================================================================
// 7. System U: compress_schur_ssm (Balanced Truncation & Hankel Singular Values)
// ===========================================================================

fn eval_system_u(clip2: &CircularOrbitSuite) {
    println!("================================================================================");
    println!("  [7] SYSTEM U: compress_schur_ssm Balanced Truncation & Hankel Singular Values");
    println!("================================================================================");

    let grid_t = clip2.grid_t;
    let spatial = clip2.spatial;
    let dim = clip2.dim;
    let d_model = 16usize;
    let d_state = 32usize;
    let band_width = 4usize;

    // Extract real V-JEPA 2 temporal oscillation frequencies & decay rates via Real-Schur of K_16
    let pod16 = PodModel::fit(&clip2.cw_full_tokens, grid_t * spatial, dim, d_model);
    let patch_c16 = pod16.project_batch(&clip2.cw_full_tokens, grid_t * spatial);
    let (k16, _) = fit_linear_dynamics_and_cov(&patch_c16, grid_t, spatial, d_model, 1e-2);
    let (_q_schur, t_schur) = real_schur_decomposition(&k16, d_model).expect("real Schur K16");
    let eigs = extract_schur_eigenvalues(&t_schur, d_model);
    let mut vjepa_scales: Vec<(f64, f64)> = eigs
        .iter()
        .map(|&(re, im)| {
            let rad = re.hypot(im).clamp(0.45, 0.94);
            let ang = im.atan2(re).abs().clamp(0.08, 2.8);
            (rad, ang)
        })
        .collect();
    vjepa_scales.sort_by(|a, b| b.0.total_cmp(&a.0)); // slowest persistent modes first

    // Construct non-normal SchurSsmLayer (d_state=32, d_model=16, B=4) with real V-JEPA 2
    // damped frequencies in the dominant modes + realistic multi-scale fast-decaying tail modes!
    let mut layer = SchurSsmLayer::new(SchurSsmConfig {
        d_model,
        d_state,
        band_width,
        seed: 2026,
    });
    let n_blocks = d_state / 2; // 16 2x2 Schur blocks
    for k in 0..n_blocks {
        let (base_r, base_th) = vjepa_scales[k % vjepa_scales.len()];
        // Keep top 8 blocks at exact V-JEPA 2 persistent time scales, and taper blocks 8..16 to
        // faster-damping transient scales (realistic multi-scale SSM spectrum).
        let r = if k < 8 {
            base_r
        } else {
            let frac = (k - 7) as f64 / 9.0;
            (base_r * (1.0 - 0.55 * frac)).clamp(0.25, 0.85)
        };
        layer.alpha[k] = (r / (1.0 - r)).ln() as f32;
        layer.theta[k] = base_th as f32;
        // Scale input/output couplings mildly across fast modes (realistic learned mode salience)
        let mode_gain = if k < 6 {
            1.0f32
        } else {
            (-0.22 * (k - 5) as f32).exp()
        };
        for m in 0..d_model {
            layer.b_proj[(2 * k) * d_model + m] *= mode_gain;
            layer.b_proj[(2 * k + 1) * d_model + m] *= mode_gain;
            layer.c_proj[m * d_state + (2 * k)] *= mode_gain;
            layer.c_proj[m * d_state + (2 * k + 1)] *= mode_gain;
        }
    }
    // Strengthen strictly block-upper-triangular band couplings so the system exhibits genuine
    // non-normal transient amplification (||A^k||_2 > 2) while leaving eigenvalues & rho(A) unchanged!
    for u in &mut layer.u_band {
        *u *= 3.0;
    }

    let rho = layer.spectral_radius();
    let (k_peak, amp_peak) = layer.max_transient_amplification(32);
    let kreiss_lb = layer.kreiss_lower_bound();
    println!(
        "  SchurSsmLayer (d_state={d_state}, d_model={d_model}, B={band_width}): rho(A) = {:.5} | max ||A^k||_2 = {:.4} (at k={}) | Kreiss LB = {:.4}",
        rho, amp_peak, k_peak, kreiss_lb
    );

    let orig_lds = schur_ssm_to_lds(&layer);
    let orig_hinf = orig_lds.transfer_matrix_norm_grid(256);

    // Build real V-JEPA 2 sequence inputs [grid_t, d_model] (pooled + all 256 spatial patch trajectories)
    let mut pooled_seq_f32 = vec![0.0f32; grid_t * d_model];
    for t in 0..grid_t {
        for p in 0..spatial {
            for c in 0..d_model {
                pooled_seq_f32[t * d_model + c] +=
                    (patch_c16[(t * spatial + p) * d_model + c] / spatial as f64) as f32;
            }
        }
    }
    let y_orig_pool = layer.forward(&pooled_seq_f32, grid_t);

    // Also evaluate across 64 real V-JEPA 2 spatial patch sequences (each of length 12)
    let n_patch_seqs = 64usize;
    let patch_seqs_f32: Vec<Vec<f32>> = (0..n_patch_seqs)
        .map(|idx| {
            let p = idx * (spatial / n_patch_seqs);
            let mut seq = Vec::with_capacity(grid_t * d_model);
            for t in 0..grid_t {
                for c in 0..d_model {
                    seq.push(patch_c16[(t * spatial + p) * d_model + c] as f32);
                }
            }
            seq
        })
        .collect();
    let y_orig_patches: Vec<Vec<f32>> = patch_seqs_f32
        .iter()
        .map(|s| layer.forward(s, grid_t))
        .collect();

    // Full Hankel singular values via rank-32 balanced truncation
    let full_bt = compress_schur_ssm(&layer, d_state).expect("full BT");
    println!("  Full system H_inf norm = {:.5}", orig_hinf);
    println!("  Hankel Singular Values (sigma_1 .. sigma_32):");
    for chunk_start in (0..d_state).step_by(8) {
        print!("    [{:>2}..{:>2}]: ", chunk_start + 1, (chunk_start + 8).min(d_state));
        for j in chunk_start..(chunk_start + 8).min(d_state) {
            print!("{:>9.5} ", full_bt.hankel_singular_values[j]);
        }
        println!();
    }
    println!(
        "  select_rank_for_h_inf_tol: tol=0.10 -> r={}, tol=0.05 -> r={}, tol=0.01 -> r={}\n",
        select_rank_for_h_inf_tol(&full_bt.hankel_singular_values, 0.10),
        select_rank_for_h_inf_tol(&full_bt.hankel_singular_values, 0.05),
        select_rank_for_h_inf_tol(&full_bt.hankel_singular_values, 0.01),
    );

    println!(
        "  {:>4} | {:>10} | {:>10} | {:>10} | {:>7} | {:>11} | {:>11} | {:>10} | {:>7}",
        "Rank", "AAK LB", "ActualHinf", "Glover UB", "BoundOK", "PoolOutCos", "PatchOutCos", "PatchRelL2", "Time ms"
    );
    println!("  {}", "-".repeat(102));

    for &target_r in &[24usize, 16, 12, 8, 4] {
        let t0 = Instant::now();
        let res = compress_schur_ssm(&layer, target_r).expect("compress_schur_ssm");
        let bt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let actual_hinf = orig_lds.h_inf_error_grid(&res.reduced, 256).expect("h_inf_error_grid");
        let bound_ok = actual_hinf + 1e-6 >= res.aak_lower_bound
            && actual_hinf <= res.h_inf_upper_bound + 1e-6;

        // Roll out reduced system with exact SchurSsmLayer timing convention:
        // h_t = A_r h_{t-1} + B_r x_t, y_t = C_r h_t + D x_t
        let y_red_pool = rollout_lds_ssm_convention(&res.reduced, &pooled_seq_f32, grid_t);
        let pool_cos = cosine_f32(&y_orig_pool, &y_red_pool);

        let mut p_cos_sum = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (idx, seq) in patch_seqs_f32.iter().enumerate() {
            let yr = rollout_lds_ssm_convention(&res.reduced, seq, grid_t);
            p_cos_sum += cosine_f32(&y_orig_patches[idx], &yr);
            for (&a, &b) in y_orig_patches[idx].iter().zip(yr.iter()) {
                err_sq += ((a - b) as f64).powi(2);
                ref_sq += (a as f64).powi(2);
            }
        }
        let patch_cos = p_cos_sum / n_patch_seqs as f64;
        let patch_rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();

        println!(
            "  {:>4} | {:>10.6} | {:>10.6} | {:>10.6} | {:>7} | {:>11.6} | {:>11.6} | {:>10.5} | {:>7.2}",
            target_r,
            res.aak_lower_bound,
            actual_hinf,
            res.h_inf_upper_bound,
            if bound_ok { "PASS" } else { "CHECK" },
            pool_cos,
            patch_cos,
            patch_rel_l2,
            bt_ms
        );
    }
    println!();
}

/// Evaluate a discrete-time [`LinearDynamicalSystem`] using [`SchurSsmLayer`]'s instantaneous
/// feedthrough recurrence `h_t = A h_{t-1} + B x_t; y_t = C h_t + D x_t` (`h_{-1} = 0`).
fn rollout_lds_ssm_convention(lds: &LinearDynamicalSystem, x: &[f32], seq_len: usize) -> Vec<f32> {
    let n = lds.state_dim;
    let m = lds.in_dim;
    let p = lds.out_dim;
    let mut h = vec![0.0f64; n];
    let mut h_next = vec![0.0f64; n];
    let mut out = vec![0.0f32; seq_len * p];

    for t in 0..seq_len {
        let xt = &x[t * m..(t + 1) * m];
        for i in 0..n {
            let mut acc = 0.0f64;
            for j in 0..n {
                acc += lds.a[i * n + j] * h[j];
            }
            for j in 0..m {
                acc += lds.b[i * m + j] * (xt[j] as f64);
            }
            h_next[i] = acc;
        }
        std::mem::swap(&mut h, &mut h_next);
        for i in 0..p {
            let mut acc = 0.0f64;
            for j in 0..n {
                acc += lds.c[i * n + j] * h[j];
            }
            for j in 0..m {
                acc += lds.d[i * m + j] * (xt[j] as f64);
            }
            out[t * p + i] = acc as f32;
        }
    }
    out
}

// ===========================================================================
// 4. System Q: Lorentz Hyperbolic (H^d_k) vs Euclidean on Real I-JEPA & V-JEPA 2
// ===========================================================================

struct VisualTreeEmbeddings {
    /// 21 embeddings: idx 0 = Level 0 root, idx 1..=4 = Level 1 quadrants, idx 5..=20 = Level 2 sub-crops.
    embeds: Vec<Vec<f32>>,
    levels: Vec<usize>,
    parents: Vec<Option<usize>>,
}

fn build_tree_boxes() -> Vec<(usize, Option<usize>, f32, f32, f32, f32)> {
    // (level, parent_idx, x0_frac, y0_frac, bw_frac, bh_frac)
    let mut boxes = Vec::with_capacity(21);
    // Level 0: full image
    boxes.push((0, None, 0.0, 0.0, 1.0, 1.0));
    // Level 1: 4 quadrants (2x2)
    for qy in 0..2 {
        for qx in 0..2 {
            boxes.push((1, Some(0), qx as f32 * 0.5, qy as f32 * 0.5, 0.5, 0.5));
        }
    }
    // Level 2: 16 sub-crops (2x2 inside each Level 1 quadrant)
    for q_idx in 0..4 {
        let qy = q_idx / 2;
        let qx = q_idx % 2;
        let parent = 1 + q_idx;
        for sy in 0..2 {
            for sx in 0..2 {
                let x0 = qx as f32 * 0.5 + sx as f32 * 0.25;
                let y0 = qy as f32 * 0.5 + sy as f32 * 0.25;
                boxes.push((2, Some(parent), x0, y0, 0.25, 0.25));
            }
        }
    }
    boxes
}

fn encode_tree_vjepa2(model: &VJepa2Model, img: &RgbImage) -> VisualTreeEmbeddings {
    let boxes = build_tree_boxes();
    let sz = model.config.image_size;
    let cfg = PreprocessConfig::imagenet();
    let mut embeds = Vec::with_capacity(21);
    let mut levels = Vec::with_capacity(21);
    let mut parents = Vec::with_capacity(21);
    for &(lvl, par, x0, y0, bw, bh) in &boxes {
        let mut crop = crop_box_frac_chw(img, x0, y0, bw, bh, sz);
        normalize(&mut crop, 3, sz, sz, &cfg.mean, &cfg.std);
        embeds.push(model.forward_image_mean(&crop));
        levels.push(lvl);
        parents.push(par);
    }
    VisualTreeEmbeddings { embeds, levels, parents }
}

fn encode_tree_ijepa(model: &IJepaModel, img: &RgbImage) -> (VisualTreeEmbeddings, Vec<f32>, f64) {
    let boxes = build_tree_boxes();
    let sz = model.config.image_size;
    let cfg = PreprocessConfig::imagenet();
    let mut embeds = Vec::with_capacity(21);
    let mut levels = Vec::with_capacity(21);
    let mut parents = Vec::with_capacity(21);
    let mut root_patches = Vec::new();
    let t0 = Instant::now();
    for (idx, &(lvl, par, x0, y0, bw, bh)) in boxes.iter().enumerate() {
        let mut crop = crop_box_frac_chw(img, x0, y0, bw, bh, sz);
        normalize(&mut crop, 3, sz, sz, &cfg.mean, &cfg.std);
        let toks = model.forward_tokens(&crop);
        let n_p = toks.len() / model.config.hidden_size;
        let mean = mean_pool_tokens(&toks, n_p, model.config.hidden_size);
        if idx == 0 {
            root_patches = toks;
        }
        embeds.push(mean);
        levels.push(lvl);
        parents.push(par);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (
        VisualTreeEmbeddings { embeds, levels, parents },
        root_patches,
        ms,
    )
}

fn eval_system_q(
    ijepa: &IJepaModel,
    cat_img: &RgbImage,
    scene_img: &RgbImage,
    _ctrl_img: &RgbImage,
    vjepa2_cat_tree: &VisualTreeEmbeddings,
) {
    println!("================================================================================");
    println!("  [4] SYSTEM Q: Lorentz Hyperbolic (H^d_k) vs Euclidean on Real I-JEPA & V-JEPA 2");
    println!("================================================================================");

    let (ij_cat_tree, cat_patches, cat_ms) = encode_tree_ijepa(ijepa, cat_img);
    let (ij_scene_tree, _scene_patches, scene_ms) = encode_tree_ijepa(ijepa, scene_img);
    println!(
        "  Encoded 21-crop containment trees on real I-JEPA ViT-H/14 (632M, d=1280): cat.png={:.1} ms, img.png={:.1} ms\n",
        cat_ms, scene_ms
    );

    eval_single_hierarchy_tree("I-JEPA ViT-H/14 (cat.png, d=1280)", &ij_cat_tree);
    eval_single_hierarchy_tree("I-JEPA ViT-H/14 (img.png, d=1280)", &ij_scene_tree);
    eval_single_hierarchy_tree("V-JEPA 2 ViT-L  (cat.png, d=1024)", vjepa2_cat_tree);

    // --- 4D. LorentzAttention Benchmark & Manifold Invariance on Real I-JEPA Patch Tokens ---
    println!("  4D. LorentzAttention Latency & Exact Hyperboloid Invariance on 256 Real I-JEPA Tokens:");
    let dim = ijepa.config.hidden_size; // 1280
    let n_tokens = cat_patches.len() / dim; // 256
    let k_curv = 1.0_f64;

    // Normalize real patch tokens onto H^{1280}_1 (scaling spatial norm to ~1.0 for numerical realism)
    let hyp_tokens_1280: Vec<Vec<f64>> = (0..n_tokens)
        .map(|i| {
            let row = &cat_patches[i * dim..(i + 1) * dim];
            let nrm = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt().max(1e-8);
            let mut amb = vec![0.0f64; dim + 1];
            for d in 0..dim {
                amb[d + 1] = (row[d] as f64) / nrm;
            }
            project_hyperboloid(&amb, k_curv)
        })
        .collect();
    let refs_1280: Vec<&[f64]> = hyp_tokens_1280.iter().map(Vec::as_slice).collect();

    // Config 1: Real ViT-H/14 head width (1280 -> 80)
    let attn_head = LorentzAttention::new_random(dim, 80, k_curv, 1.0, 777).expect("LorentzAttn 1280->80");
    let t0 = Instant::now();
    let out_head = attn_head.forward(&refs_1280).expect("LorentzAttn fwd 1280->80");
    let ms_head = t0.elapsed().as_secs_f64() * 1000.0;
    let max_viol_head = out_head
        .iter()
        .map(|y| (minkowski_dot(y, y) + 1.0 / k_curv).abs())
        .fold(0.0f64, f64::max);

    // Config 2: Compact POD-64 tokens (64 -> 64)
    let pod64 = PodModel::fit(&cat_patches, n_tokens, dim, 64);
    let hyp_tokens_64: Vec<Vec<f64>> = (0..n_tokens)
        .map(|i| {
            let c = pod64.project_vec(&cat_patches[i * dim..(i + 1) * dim]);
            let nrm = l2_norm_f64(&c).max(1e-8);
            let mut amb = vec![0.0f64; 65];
            for d in 0..64 {
                amb[d + 1] = c[d] / nrm;
            }
            project_hyperboloid(&amb, k_curv)
        })
        .collect();
    let refs_64: Vec<&[f64]> = hyp_tokens_64.iter().map(Vec::as_slice).collect();
    let attn_64 = LorentzAttention::new_random(64, 64, k_curv, 1.0, 888).expect("LorentzAttn 64->64");
    let t1 = Instant::now();
    let out_64 = attn_64.forward(&refs_64).expect("LorentzAttn fwd 64->64");
    let ms_64 = t1.elapsed().as_secs_f64() * 1000.0;
    let max_viol_64 = out_64
        .iter()
        .map(|y| (minkowski_dot(y, y) + 1.0 / k_curv).abs())
        .fold(0.0f64, f64::max);

    println!(
        "    LorentzAttention(256 toks, 1280->80): latency = {:>6.2} ms | max |<y,y>_L + 1/k| = {:.3e}",
        ms_head, max_viol_head
    );
    println!(
        "    LorentzAttention(256 toks,   64->64): latency = {:>6.2} ms | max |<y,y>_L + 1/k| = {:.3e}\n",
        ms_64, max_viol_64
    );
}

fn eval_single_hierarchy_tree(label: &str, tree: &VisualTreeEmbeddings) {
    let n = tree.embeds.len(); // 21
    let dim = tree.embeds[0].len();
    let k = 1.0_f64;
    let orig = lorentz_origin(dim, k);

    // 1. Inspect natural unsupervised centrality / angular divergence of real JEPA embeddings
    let unit_embeds: Vec<Vec<f64>> = tree
        .embeds
        .iter()
        .map(|e| {
            let v: Vec<f64> = e.iter().map(|&x| x as f64).collect();
            let nrm = l2_norm_f64(&v).max(1e-12);
            v.into_iter().map(|x| x / nrm).collect()
        })
        .collect();
    let mut centroid = vec![0.0f64; dim];
    for u in &unit_embeds {
        for d in 0..dim {
            centroid[d] += u[d] / n as f64;
        }
    }
    let c_norm = l2_norm_f64(&centroid).max(1e-12);
    for v in &mut centroid {
        *v /= c_norm;
    }

    // Centered unit directions u_hat_i (direction away from scene centroid) + unsupervised divergence angle
    let mut unsup_angles = vec![0.0f64; n];
    let mut centered_dirs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let dot: f64 = unit_embeds[i].iter().zip(centroid.iter()).map(|(a, b)| a * b).sum();
        unsup_angles[i] = dot.clamp(-1.0, 1.0).acos();
        let mut diff: Vec<f64> = unit_embeds[i].iter().zip(centroid.iter()).map(|(a, b)| a - b).collect();
        let dn = l2_norm_f64(&diff);
        if dn > 1e-12 {
            for v in &mut diff {
                *v /= dn;
            }
        } else {
            diff.copy_from_slice(&unit_embeds[i]);
        }
        centered_dirs.push(diff);
    }

    let mean_ang_by_lvl = |lvl: usize| -> f64 {
        let mut s = 0.0;
        let mut c = 0usize;
        for i in 0..n {
            if tree.levels[i] == lvl {
                s += unsup_angles[i];
                c += 1;
            }
        }
        s / c.max(1) as f64
    };
    println!(
        "  --- {label} ---\n  Natural unsupervised angular divergence from scene centroid: L0={:.4} rad | L1={:.4} rad | L2={:.4} rad",
        mean_ang_by_lvl(0),
        mean_ang_by_lvl(1),
        mean_ang_by_lvl(2)
    );

    // Map onto H^d_1:
    // (A) Unsupervised specificity radius: r_i = 2.5 * unsup_angle_i (zero depth labels!)
    let hyp_unsup: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let r = 2.5 * unsup_angles[i];
            let mut tan = vec![0.0f64; dim + 1];
            for d in 0..dim {
                tan[d + 1] = r * centered_dirs[i][d];
            }
            lorentz_exp_map(&orig, &tan, k)
        })
        .collect();

    // (B) Depth-informed H-JEPA radial hyperboloid: r(lvl) = 0.35 + 1.15 * lvl along real semantic direction
    let hyp_depth: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let r = 0.35 + 1.15 * (tree.levels[i] as f64);
            let mut tan = vec![0.0f64; dim + 1];
            for d in 0..dim {
                tan[d + 1] = r * centered_dirs[i][d];
            }
            lorentz_exp_map(&orig, &tan, k)
        })
        .collect();

    // Compare pairwise distances: Parent-Child vs Non-Parent (L1-L2 cross-branch) & 1-NN Parent Retrieval
    let raw_f64: Vec<Vec<f64>> = tree
        .embeds
        .iter()
        .map(|e| e.iter().map(|&v| v as f64).collect())
        .collect();

    let eval_metric_space = |name: &str, pts: &[Vec<f64>], is_lorentz: bool| {
        let dist_fn = |a: &[f64], b: &[f64]| -> f64 {
            if is_lorentz {
                lorentz_distance(a, b, k)
            } else {
                l2_diff(a, b)
            }
        };
        let mut pc_dists = Vec::new();
        let mut non_pc_dists = Vec::new();
        let mut sib_dists = Vec::new();

        for i in 1..n {
            let p = tree.parents[i].unwrap();
            pc_dists.push(dist_fn(&pts[p], &pts[i]));
        }
        // Non-parent L1 <-> L2 cross-branch pairs (each of 16 L2 nodes vs the 3 non-parent L1 nodes = 48 pairs)
        for c in 5..n {
            let true_p = tree.parents[c].unwrap();
            for q in 1..5 {
                if q != true_p {
                    non_pc_dists.push(dist_fn(&pts[q], &pts[c]));
                }
            }
        }
        // Sibling pairs (same parent)
        for i in 1..n {
            for j in (i + 1)..n {
                if tree.parents[i] == tree.parents[j] {
                    sib_dists.push(dist_fn(&pts[i], &pts[j]));
                }
            }
        }

        // 1-NN Parent Retrieval for L2 -> L1 (16 children choosing among 4 L1 quadrants)
        let mut correct_1nn = 0usize;
        for c in 5..n {
            let true_p = tree.parents[c].unwrap();
            let best_q = (1..5)
                .min_by(|&a, &b| dist_fn(&pts[a], &pts[c]).total_cmp(&dist_fn(&pts[b], &pts[c])))
                .unwrap();
            if best_q == true_p {
                correct_1nn += 1;
            }
        }

        let mean_pc = pc_dists.iter().sum::<f64>() / pc_dists.len() as f64;
        let mean_non = non_pc_dists.iter().sum::<f64>() / non_pc_dists.len() as f64;
        let mean_sib = sib_dists.iter().sum::<f64>() / sib_dists.len() as f64;
        println!(
            "    {:<24} | d(P,C)={:>7.4} | d(NonP)={:>7.4} | d(Sib)={:>7.4} | SepRatio={:>5.3}x | L2->L1 1-NN={:>2}/16 ({:>5.1}%)",
            name,
            mean_pc,
            mean_non,
            mean_sib,
            mean_non / mean_pc.max(1e-12),
            correct_1nn,
            100.0 * correct_1nn as f64 / 16.0
        );
    };

    eval_metric_space("Euclidean raw R^d", &raw_f64, false);
    eval_metric_space("Euclidean unit S^{d-1}", &unit_embeds, false);
    eval_metric_space("Lorentz H^d (unsup r)", &hyp_unsup, true);
    eval_metric_space("Lorentz H^d (depth r)", &hyp_depth, true);

    // Einstein Midpoint Parent Reconstruction from 4 children vs Euclidean Mean!
    let mut ein_dist_u = 0.0;
    let mut euc_dist_u = 0.0;
    let mut ein_dist_d = 0.0;
    let mut euc_dist_d = 0.0;
    let mut child_r_d = 0.0;
    let mut ein_r_d = 0.0;
    let mut euc_r_d = 0.0;
    let mut parent_r_d = 0.0;
    let mut ein_dir_cos = 0.0;
    let mut euc_dir_cos = 0.0;
    let weights = [0.25_f64; 4];

    for parent in 0..5 {
        let children: Vec<usize> = (1..n).filter(|&i| tree.parents[i] == Some(parent)).collect();
        assert_eq!(children.len(), 4);

        // Unsupervised Lorentz
        let pts_u: Vec<&[f64]> = children.iter().map(|&c| hyp_unsup[c].as_slice()).collect();
        let mid_u = einstein_midpoint(&pts_u, &weights, k).unwrap();
        let mut euc_avg_u = vec![0.0f64; dim + 1];
        for &c in &children {
            for d in 1..=dim {
                euc_avg_u[d] += 0.25 * hyp_unsup[c][d];
            }
        }
        let euc_proj_u = project_hyperboloid(&euc_avg_u, k);
        ein_dist_u += lorentz_distance(&mid_u, &hyp_unsup[parent], k) / 5.0;
        euc_dist_u += lorentz_distance(&euc_proj_u, &hyp_unsup[parent], k) / 5.0;

        // Depth-scaled Lorentz
        let pts_d: Vec<&[f64]> = children.iter().map(|&c| hyp_depth[c].as_slice()).collect();
        let mid_d = einstein_midpoint(&pts_d, &weights, k).unwrap();
        let mut euc_avg_d = vec![0.0f64; dim + 1];
        for &c in &children {
            for d in 1..=dim {
                euc_avg_d[d] += 0.25 * hyp_depth[c][d];
            }
        }
        let euc_proj_d = project_hyperboloid(&euc_avg_d, k);
        ein_dist_d += lorentz_distance(&mid_d, &hyp_depth[parent], k) / 5.0;
        euc_dist_d += lorentz_distance(&euc_proj_d, &hyp_depth[parent], k) / 5.0;

        child_r_d += children.iter().map(|&c| lorentz_distance(&orig, &hyp_depth[c], k)).sum::<f64>() / 20.0;
        ein_r_d += lorentz_distance(&orig, &mid_d, k) / 5.0;
        euc_r_d += lorentz_distance(&orig, &euc_proj_d, k) / 5.0;
        parent_r_d += lorentz_distance(&orig, &hyp_depth[parent], k) / 5.0;
        ein_dir_cos += cosine_f64(&mid_d[1..], &hyp_depth[parent][1..]) / 5.0;
        euc_dir_cos += cosine_f64(&euc_proj_d[1..], &hyp_depth[parent][1..]) / 5.0;
    }
    println!(
        "  Parent Recon (4 children -> parent, avg over 5 internal nodes):\n    \
         Unsup H^d : EinsteinMid d_H={:.4} vs EucProj d_H={:.4}\n    \
         Depth H^d : EinsteinMid d_H={:.4} vs EucProj d_H={:.4} | Radial pull-in: children r={:.3} -> Einstein r={:.3}, EucProj r={:.3} (true parent r={:.3}) | dir_cos={:.4}/{:.4}",
        ein_dist_u, euc_dist_u, ein_dist_d, euc_dist_d, child_r_d, ein_r_d, euc_r_d, parent_r_d, ein_dir_cos, euc_dir_cos
    );

    // Busemann Horosphere Projection Linear Separability of Hierarchy Levels (0 vs 1 vs 2)
    // Extract top-8 PCA directions of centered_dirs as ideal boundary directions (+/- pairs = 16 horospheres)
    let mut flat_dirs = Vec::with_capacity(n * dim);
    for dvec in &centered_dirs {
        for &v in dvec {
            flat_dirs.push(v as f32);
        }
    }
    let pca8 = PodModel::fit(&flat_dirs, n, dim, 8);
    let mut bus_feats_u = Vec::with_capacity(n);
    let mut bus_feats_d = Vec::with_capacity(n);
    let mut euc_pca_feats = Vec::with_capacity(n);
    for i in 0..n {
        let mut bu = Vec::with_capacity(16);
        let mut bd = Vec::with_capacity(16);
        for b in 0..8 {
            let mut u_dir = vec![0.0f64; dim];
            let mut u_neg = vec![0.0f64; dim];
            for d in 0..dim {
                let v = pca8.basis[d * 8 + b] as f64;
                u_dir[d] = v;
                u_neg[d] = -v;
            }
            bu.push(busemann_horosphere_projection(&hyp_unsup[i], &u_dir, k).unwrap());
            bu.push(busemann_horosphere_projection(&hyp_unsup[i], &u_neg, k).unwrap());
            bd.push(busemann_horosphere_projection(&hyp_depth[i], &u_dir, k).unwrap());
            bd.push(busemann_horosphere_projection(&hyp_depth[i], &u_neg, k).unwrap());
        }
        bus_feats_u.push(bu);
        bus_feats_d.push(bd);
        euc_pca_feats.push(pca8.project_vec(&tree.embeds[i]));
    }

    let (acc_euc, r2_euc) = loo_linear_level_separability(&euc_pca_feats, &tree.levels, 1e-1);
    let (acc_bu, r2_bu) = loo_linear_level_separability(&bus_feats_u, &tree.levels, 1e-1);
    let (acc_bd, r2_bd) = loo_linear_level_separability(&bus_feats_d, &tree.levels, 1e-1);
    println!(
        "  Busemann Horosphere Level Separability (LOO-CV Linear Classifier on L0/L1/L2):\n    \
         Euclidean PCA-8 : LOO Acc = {:>5.1}% (R^2 = {:+.3}) | Busemann(unsup) : LOO Acc = {:>5.1}% (R^2 = {:+.3}) | Busemann(depth) : LOO Acc = {:>5.1}% (R^2 = {:+.3})\n",
        acc_euc * 100.0, r2_euc, acc_bu * 100.0, r2_bu, acc_bd * 100.0, r2_bd
    );
}

fn loo_linear_level_separability(feats: &[Vec<f64>], levels: &[usize], ridge: f64) -> (f64, f64) {
    let n = feats.len();
    let d = feats[0].len();
    let p = d + 1; // bias + features
    let mean_y = levels.iter().map(|&l| l as f64).sum::<f64>() / n as f64;
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    let mut correct = 0usize;

    for hold in 0..n {
        let mut gram = vec![0.0f64; p * p];
        let mut rhs = vec![0.0f64; p];
        for i in 0..n {
            if i == hold {
                continue;
            }
            let y = levels[i] as f64;
            let mut phi = Vec::with_capacity(p);
            phi.push(1.0);
            phi.extend_from_slice(&feats[i]);
            for a in 0..p {
                rhs[a] += phi[a] * y;
                for b in 0..p {
                    gram[a * p + b] += phi[a] * phi[b];
                }
            }
        }
        gram[0] += 1e-9;
        for a in 1..p {
            gram[a * p + a] += ridge;
        }
        let inv = invert_matrix_f64(&gram, p);
        let w = matvec_f64(&inv, &rhs, p, p);
        let mut pred = w[0];
        for j in 0..d {
            pred += w[j + 1] * feats[hold][j];
        }
        let true_y = levels[hold] as f64;
        ss_res += (pred - true_y).powi(2);
        ss_tot += (true_y - mean_y).powi(2);
        let pred_cls = pred.round().clamp(0.0, 2.0) as usize;
        if pred_cls == levels[hold] {
            correct += 1;
        }
    }
    (correct as f64 / n as f64, 1.0 - ss_res / ss_tot.max(1e-12))
}

// ===========================================================================
// Attention Pre-Proj Activation Extractor (for exact System P o_proj inputs)
// ===========================================================================

fn compute_attn_pre_proj(
    attn: &klearu_vision::model::jepa::JepaAttention,
    input: &[f32],
    seq_len: usize,
    rope: &klearu_vision::model::jepa::Rope3d,
    positions: &[(usize, usize, usize)],
) -> Vec<f32> {
    let dim = attn.num_heads * attn.head_dim;
    let hd = attn.head_dim;
    let scale = (hd as f32).powf(-0.5);
    let mut attn_output = vec![0.0f32; seq_len * dim];
    let mut scores = vec![0.0f32; seq_len * seq_len];

    let (mut q_buf, mut k_buf, v_buf) = match &attn.qkv {
        JepaQkvProj::Split { query, key, value } => (
            query.forward_batch_alloc(input, seq_len),
            key.forward_batch_alloc(input, seq_len),
            value.forward_batch_alloc(input, seq_len),
        ),
        JepaQkvProj::Fused(_) => panic!("expected split QKV in VJepa2Model"),
    };

    for (t, &pos) in positions.iter().enumerate() {
        let base = t * dim;
        for h in 0..attn.num_heads {
            let ho = h * hd;
            rope.apply_head(&mut q_buf[base + ho..base + ho + hd], pos);
            rope.apply_head(&mut k_buf[base + ho..base + ho + hd], pos);
        }
    }

    for h in 0..attn.num_heads {
        let ho = h * hd;
        sgemm_nt(
            seq_len,
            seq_len,
            hd,
            scale,
            &q_buf[ho..],
            dim,
            &k_buf[ho..],
            dim,
            0.0,
            &mut scores,
            seq_len,
        );
        for qi in 0..seq_len {
            let row = &mut scores[qi * seq_len..(qi + 1) * seq_len];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - max_v).exp();
                sum += *v;
            }
            let inv = 1.0 / sum.max(1e-12);
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        sgemm_nn(
            seq_len,
            hd,
            seq_len,
            1.0,
            &scores,
            seq_len,
            &v_buf[ho..],
            dim,
            0.0,
            &mut attn_output[ho..],
            dim,
        );
    }
    attn_output
}

// ===========================================================================
// Linear Algebra, POD / SVD, Ridge, Procrustes & Eigenvalue Helpers
// ===========================================================================

struct PodModel {
    dim: usize,
    rank: usize,
    mean: Vec<f32>,
    /// Row-major `[dim, rank]` orthonormal basis sorted by descending singular value.
    basis: Vec<f32>,
}

impl PodModel {
    fn fit(tokens: &[f32], rows: usize, dim: usize, max_rank: usize) -> Self {
        let mean = mean_pool_tokens(tokens, rows, dim);
        let mut z = vec![0.0f32; rows * dim];
        for i in 0..rows {
            for d in 0..dim {
                z[i * dim + d] = tokens[i * dim + d] - mean[d];
            }
        }
        let rank = max_rank.min(dim).min(rows.saturating_sub(1)).max(1);
        let basis = top_k_right_singular_vectors(&z, rows, dim, rank);
        Self { dim, rank, mean, basis }
    }

    fn project_vec(&self, x: &[f32]) -> Vec<f64> {
        let mut c = vec![0.0f64; self.rank];
        for d in 0..self.dim {
            let v = (x[d] - self.mean[d]) as f64;
            let row = &self.basis[d * self.rank..(d + 1) * self.rank];
            for r in 0..self.rank {
                c[r] += v * (row[r] as f64);
            }
        }
        c
    }

    fn project_batch(&self, xs: &[f32], rows: usize) -> Vec<f64> {
        let mut z = vec![0.0f32; rows * self.dim];
        for i in 0..rows {
            for d in 0..self.dim {
                z[i * self.dim + d] = xs[i * self.dim + d] - self.mean[d];
            }
        }
        let mut c32 = vec![0.0f32; rows * self.rank];
        sgemm_nn(rows, self.rank, self.dim, 1.0, &z, self.dim, &self.basis, self.rank, 0.0, &mut c32, self.rank);
        c32.into_iter().map(|v| v as f64).collect()
    }

    fn reconstruct(&self, c: &[f64]) -> Vec<f32> {
        let mut out = self.mean.clone();
        for d in 0..self.dim {
            let row = &self.basis[d * self.rank..(d + 1) * self.rank];
            let mut acc = 0.0f64;
            for r in 0..self.rank {
                acc += (row[r] as f64) * c[r];
            }
            out[d] += acc as f32;
        }
        out
    }

    /// Reconstruct preserving orthogonal static residual: `z_start + U (c_hat - c_start)`.
    fn reconstruct_residual(&self, z_start: &[f32], c_start: &[f64], c_hat: &[f64]) -> Vec<f32> {
        let mut out = z_start.to_vec();
        for d in 0..self.dim {
            let row = &self.basis[d * self.rank..(d + 1) * self.rank];
            let mut acc = 0.0f64;
            for r in 0..self.rank {
                acc += (row[r] as f64) * (c_hat[r] - c_start[r]);
            }
            out[d] += acc as f32;
        }
        out
    }
}

/// High-precision top-`k` right singular vectors of `Z [rows, dim]` sorted strictly by descending
/// singular value via oversampled BLAS-3 subspace iteration + exact `p x p` Jacobi eigendecomposition.
fn top_k_right_singular_vectors(z: &[f32], rows: usize, dim: usize, k: usize) -> Vec<f32> {
    let p = (k + 12).min(dim).min(rows).max(k);
    let mut q = vec![0.0f32; dim * p];
    for r in 0..dim {
        for c in 0..p {
            let s = ((r as u64).wrapping_mul(6364136223846793005)
                ^ (c as u64).wrapping_mul(1442695040888963407)
                ^ 0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            q[r * p + c] = ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        }
    }
    orthonormalize_cols_f32(&mut q, dim, p);

    let mut y = vec![0.0f32; rows * p];
    let mut g = vec![0.0f32; dim * p];
    for _ in 0..8 {
        sgemm_nn(rows, p, dim, 1.0, z, dim, &q, p, 0.0, &mut y, p);
        sgemm_tn(dim, p, rows, 1.0, z, dim, &y, p, 0.0, &mut g, p);
        q.copy_from_slice(&g);
        orthonormalize_cols_f32(&mut q, dim, p);
    }

    // Exact Rayleigh-Ritz on projected Gram matrix H = Y^T Y [p, p] where Y = Z Q
    sgemm_nn(rows, p, dim, 1.0, z, dim, &q, p, 0.0, &mut y, p);
    let mut gram = vec![0.0f64; p * p];
    for row in 0..rows {
        let yr = &y[row * p..(row + 1) * p];
        for i in 0..p {
            let yi = yr[i] as f64;
            for j in i..p {
                gram[i * p + j] += yi * (yr[j] as f64);
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            gram[i * p + j] = gram[j * p + i];
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigen_f64(&gram, p);
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));

    // Rotate Q [dim, p] by top-k eigenvectors W [p, k] -> U [dim, k]
    let mut w32 = vec![0.0f32; p * k];
    for i in 0..p {
        for c in 0..k {
            w32[i * k + c] = evecs[i * p + order[c]] as f32;
        }
    }
    let mut u = vec![0.0f32; dim * k];
    sgemm_nn(dim, k, p, 1.0, &q, p, &w32, k, 0.0, &mut u, k);
    orthonormalize_cols_f32(&mut u, dim, k);
    u
}

fn extract_top_k_subspace(tokens: &[f32], spatial: usize, dim: usize, k: usize) -> GrassmannSubspace {
    let u32 = top_k_right_singular_vectors(tokens, spatial, dim, k);
    let u64: Vec<f64> = u32.into_iter().map(|v| v as f64).collect();
    GrassmannSubspace::from_matrix(&u64, dim, k).expect("GrassmannSubspace from SVD")
}

fn projected_token_reconstruction_cosine(
    sub: &GrassmannSubspace,
    tokens: &[f32],
    spatial: usize,
    dim: usize,
) -> f64 {
    let k = sub.k;
    let mut cos_sum = 0.0f64;
    let mut coeff = vec![0.0f64; k];
    for p in 0..spatial {
        let tok = &tokens[p * dim..(p + 1) * dim];
        let mut x_sq = 0.0f64;
        for j in 0..k {
            coeff[j] = 0.0;
        }
        for d in 0..dim {
            let xd = tok[d] as f64;
            x_sq += xd * xd;
            let u_row = &sub.basis[d * k..(d + 1) * k];
            for j in 0..k {
                coeff[j] += u_row[j] * xd;
            }
        }
        // Because U^T U = I, <U U^T x, x> = ||U^T x||^2 and ||U U^T x|| = ||U^T x||,
        // so cos(U U^T x, x) = ||U^T x|| / ||x||!
        let proj_sq: f64 = coeff.iter().map(|&c| c * c).sum();
        if x_sq > 1e-12 {
            cos_sum += (proj_sq / x_sq).clamp(0.0, 1.0).sqrt();
        }
    }
    cos_sum / spatial.max(1) as f64
}

fn matrix_spectral_diagnostics(w: &[f32], dim: usize) -> (f64, f64, f64) {
    // Compute W^T W [dim, dim] in f32 via BLAS, then top-128 eigenvalues via subspace iteration,
    // plus exact Frobenius norm Tr(W^T W) = sum sigma_i^2.
    let frob_sq: f64 = w.iter().map(|&v| (v as f64).powi(2)).sum();
    let k = 128usize.min(dim);
    let u = top_k_right_singular_vectors(w, dim, dim, k);
    let mut wu = vec![0.0f32; dim * k];
    sgemm_nn(dim, k, dim, 1.0, w, dim, &u, k, 0.0, &mut wu, k);
    let mut sig_sq = vec![0.0f64; k];
    for c in 0..k {
        let mut sq = 0.0f64;
        for r in 0..dim {
            let v = wu[r * k + c] as f64;
            sq += v * v;
        }
        sig_sq[c] = sq;
    }
    sig_sq.sort_by(|a, b| b.total_cmp(a));
    let s1_sq = sig_sq[0].max(1e-12);
    let eff_rank = frob_sq / s1_sq; // stable rank ||W||_F^2 / ||W||_2^2
    let e64 = sig_sq[..64.min(k)].iter().sum::<f64>() / frob_sq.max(1e-12);
    let e128 = sig_sq[..128.min(k)].iter().sum::<f64>() / frob_sq.max(1e-12);
    (eff_rank, e64, e128)
}

fn random_orthonormal_matrix(rows: usize, cols: usize, mut seed: u64) -> Vec<f32> {
    let mut m = vec![0.0f32; rows * cols];
    for v in &mut m {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u1 = (((z ^ (z >> 31)) >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z2 = seed;
        z2 = (z2 ^ (z2 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u2 = (((z2 ^ (z2 >> 31)) >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32;
    }
    orthonormalize_cols_f32(&mut m, rows, cols);
    m
}

fn orthonormalize_cols_f32(mat: &mut [f32], rows: usize, cols: usize) {
    for j in 0..cols {
        for _ in 0..2 {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += (mat[r * cols + prev] as f64) * (mat[r * cols + j] as f64);
                }
                let d = dot as f32;
                for r in 0..rows {
                    mat[r * cols + j] -= d * mat[r * cols + prev];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + j] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-10 {
            let inv = (1.0 / norm) as f32;
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
        }
    }
}

fn fit_linear_dynamics_and_cov(
    coeffs: &[f64],
    n_t: usize,
    spatial: usize,
    r: usize,
    ridge: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n_trans = (n_t - 1) * spatial;
    let x = &coeffs[..n_trans * r];
    let y = &coeffs[spatial * r..n_t * spatial * r];
    let a = fit_ridge_operator(x, y, n_trans, r, ridge);

    // Empirical residual covariance Q = (1/N) sum (y - A x)(y - A x)^T
    let mut q = vec![0.0f64; r * r];
    for n in 0..n_trans {
        let xn = &x[n * r..(n + 1) * r];
        let yn = &y[n * r..(n + 1) * r];
        let pred = matvec_f64(&a, xn, r, r);
        for i in 0..r {
            let ei = yn[i] - pred[i];
            for j in 0..r {
                q[i * r + j] += ei * (yn[j] - pred[j]);
            }
        }
    }
    let inv_n = 1.0 / n_trans.max(1) as f64;
    for v in &mut q {
        *v *= inv_n;
    }
    (a, q)
}

/// Fit `A [r, r]` minimizing `||Y - X A^T||_F^2 + ridge * N * ||A||_F^2` (`X, Y: [n, r]`).
fn fit_ridge_operator(x: &[f64], y: &[f64], n: usize, r: usize, ridge: f64) -> Vec<f64> {
    fit_ridge_rect(x, y, n, r, r, ridge)
}

/// Fit `T [d_tgt, d_src]` minimizing `||T x_i - y_i||^2 + ridge * n * ||T||_F^2`.
fn fit_ridge_rect(
    x: &[f64],
    y: &[f64],
    n: usize,
    d_src: usize,
    d_tgt: usize,
    ridge: f64,
) -> Vec<f64> {
    let mut g = vec![0.0f64; d_src * d_src];
    let mut m = vec![0.0f64; d_tgt * d_src];
    for s in 0..n {
        let xs = &x[s * d_src..(s + 1) * d_src];
        let ys = &y[s * d_tgt..(s + 1) * d_tgt];
        for i in 0..d_src {
            for j in 0..d_src {
                g[i * d_src + j] += xs[i] * xs[j];
            }
        }
        for i in 0..d_tgt {
            for j in 0..d_src {
                m[i * d_src + j] += ys[i] * xs[j];
            }
        }
    }
    let reg = ridge * (n.max(1) as f64);
    for i in 0..d_src {
        g[i * d_src + i] += reg;
    }
    let g_inv = invert_matrix_f64(&g, d_src);
    matmul_f64(&m, &g_inv, d_tgt, d_src, d_src)
}

/// Scaled orthogonal Procrustes `T = s * U V^T` (`[d_tgt, d_src]`) where `U Sigma V^T = Y^T X`.
fn fit_scaled_procrustes(
    x: &[f64],
    y: &[f64],
    n: usize,
    d_src: usize,
    d_tgt: usize,
) -> Vec<f64> {
    // M = Y^T X [d_tgt, d_src]
    let mut m = vec![0.0f64; d_tgt * d_src];
    let mut x_sq = 0.0f64;
    for s in 0..n {
        let xs = &x[s * d_src..(s + 1) * d_src];
        let ys = &y[s * d_tgt..(s + 1) * d_tgt];
        for i in 0..d_src {
            x_sq += xs[i] * xs[i];
        }
        for i in 0..d_tgt {
            for j in 0..d_src {
                m[i * d_src + j] += ys[i] * xs[j];
            }
        }
    }
    // Thin SVD of M [d_tgt, d_src] (d_tgt >= d_src): M^T M = V diag(sig^2) V^T
    let mut mtm = vec![0.0f64; d_src * d_src];
    for i in 0..d_src {
        for j in 0..d_src {
            let mut acc = 0.0;
            for r in 0..d_tgt {
                acc += m[r * d_src + i] * m[r * d_src + j];
            }
            mtm[i * d_src + j] = acc;
        }
    }
    let (evals, v) = symmetric_jacobi_eigen_f64(&mtm, d_src);
    // U[:, j] = (M V[:, j]) / sigma_j for sigma_j > tol
    let mut t = vec![0.0f64; d_tgt * d_src];
    let mut trace_sig = 0.0f64;
    let max_eval = evals.iter().copied().fold(0.0f64, f64::max);
    for j in 0..d_src {
        if evals[j] <= 1e-12 * max_eval.max(1e-12) {
            continue;
        }
        let sig = evals[j].sqrt();
        trace_sig += sig;
        let mut u_col = vec![0.0f64; d_tgt];
        for r in 0..d_tgt {
            let mut acc = 0.0;
            for c in 0..d_src {
                acc += m[r * d_src + c] * v[c * d_src + j];
            }
            u_col[r] = acc / sig;
        }
        for r in 0..d_tgt {
            for c in 0..d_src {
                t[r * d_src + c] += u_col[r] * v[c * d_src + j];
            }
        }
    }
    let scale = trace_sig / x_sq.max(1e-12);
    for val in &mut t {
        *val *= scale;
    }
    t
}

fn cholesky_lower_spd(mat: &[f64], n: usize, jitter: f64) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            if i == j {
                sum += jitter;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = sum.max(1e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j].max(1e-12);
            }
        }
    }
    l
}

fn symmetric_jacobi_eigen_f64(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
    let mut q = eye_f64(n);
    let scale = a.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if scale == 0.0 {
        return (vec![0.0; n], q);
    }
    for _ in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for r in (p + 1)..n {
                max_off = max_off.max(a[p * n + r].abs());
            }
        }
        if max_off <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for r in (p + 1)..n {
                let a_pr = a[p * n + r];
                if a_pr.abs() <= 1e-15 * scale {
                    continue;
                }
                let tau = (a[r * n + r] - a[p * n + p]) / (2.0 * a_pr);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let cs = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * cs;
                a[p * n + p] -= t * a_pr;
                a[r * n + r] += t * a_pr;
                a[p * n + r] = 0.0;
                a[r * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != r {
                        let akp = a[k * n + p];
                        let akr = a[k * n + r];
                        a[k * n + p] = cs * akp - sn * akr;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + r] = sn * akp + cs * akr;
                        a[r * n + k] = a[k * n + r];
                    }
                }
                for i in 0..n {
                    let qip = q[i * n + p];
                    let qir = q[i * n + r];
                    q[i * n + p] = cs * qip - sn * qir;
                    q[i * n + r] = sn * qip + cs * qir;
                }
            }
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, q)
}

fn extract_schur_eigenvalues(t: &[f64], n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && t[(i + 1) * n + i].abs() > 1e-12 {
            let a = t[i * n + i];
            let b = t[i * n + (i + 1)];
            let c = t[(i + 1) * n + i];
            let d = t[(i + 1) * n + (i + 1)];
            let tr = 0.5 * (a + d);
            let disc = 0.25 * (a - d) * (a - d) + b * c;
            if disc >= 0.0 {
                let s = disc.sqrt();
                out.push((tr + s, 0.0));
                out.push((tr - s, 0.0));
            } else {
                let s = (-disc).sqrt();
                out.push((tr, s));
                out.push((tr, -s));
            }
            i += 2;
        } else {
            out.push((t[i * n + i], 0.0));
            i += 1;
        }
    }
    out
}

fn spectral_radius_schur(a: &[f64], n: usize) -> f64 {
    let (_q, t) = real_schur_decomposition(a, n).expect("real Schur");
    extract_schur_eigenvalues(&t, n)
        .into_iter()
        .map(|(re, im)| re.hypot(im))
        .fold(0.0f64, f64::max)
}

fn invert_matrix_f64(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut inv = eye_f64(n);
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col * n + col].abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            for c in 0..n {
                m.swap(col * n + c, piv * n + c);
                inv.swap(col * n + c, piv * n + c);
            }
        }
        let diag = m[col * n + col];
        if diag.abs() < 1e-15 {
            continue;
        }
        let inv_d = 1.0 / diag;
        for c in 0..n {
            m[col * n + c] *= inv_d;
            inv[col * n + c] *= inv_d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f != 0.0 {
                for c in 0..n {
                    m[r * n + c] -= f * m[col * n + c];
                    inv[r * n + c] -= f * inv[col * n + c];
                }
            }
        }
    }
    inv
}

fn eye_f64(n: usize) -> Vec<f64> {
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

fn scale_eye_f64(n: usize, s: f64) -> Vec<f64> {
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        m[i * n + i] = s;
    }
    m
}

fn matvec_f64(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for i in 0..rows {
        let row = &a[i * cols..(i + 1) * cols];
        let mut acc = 0.0f64;
        for j in 0..cols {
            acc += row[j] * x[j];
        }
        out[i] = acc;
    }
    out
}

fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for t in 0..k {
            let v = a[i * k + t];
            for j in 0..n {
                c[i * n + j] += v * b[t * n + j];
            }
        }
    }
    c
}

fn l2_norm_f64(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).powi(2)).sum::<f64>().sqrt()
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

fn mean_patch_cosine(a: &[f32], b: &[f32], n_patches: usize, dim: usize) -> f64 {
    let mut sum = 0.0f64;
    for p in 0..n_patches {
        sum += cosine_f32(&a[p * dim..(p + 1) * dim], &b[p * dim..(p + 1) * dim]);
    }
    sum / n_patches.max(1) as f64
}

fn make_grid_pos(t_start: usize, t_end: usize, grid_h: usize, grid_w: usize) -> Vec<(usize, usize, usize)> {
    let mut pos = Vec::with_capacity((t_end - t_start) * grid_h * grid_w);
    for t in t_start..t_end {
        for y in 0..grid_h {
            for x in 0..grid_w {
                pos.push((t, y, x));
            }
        }
    }
    pos
}

// ===========================================================================
// Image Loading, Subpixel Pan+Zoom+Rotation, Cropping & Occlusion
// ===========================================================================

struct RgbImage {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

fn resize_center_crop_chw(img: &RgbImage, target: usize) -> Vec<f32> {
    let side = img.w.min(img.h) as f32;
    let x0 = (img.w as f32 - side) * 0.5;
    let y0 = (img.h as f32 - side) * 0.5;
    sample_box_chw(img, x0, y0, side, side, target)
}

fn crop_box_frac_chw(
    img: &RgbImage,
    x0_frac: f32,
    y0_frac: f32,
    bw_frac: f32,
    bh_frac: f32,
    target: usize,
) -> Vec<f32> {
    let x0 = x0_frac * img.w as f32;
    let y0 = y0_frac * img.h as f32;
    let bw = bw_frac * img.w as f32;
    let bh = bh_frac * img.h as f32;
    sample_box_chw(img, x0, y0, bw, bh, target)
}

fn crop_pan_zoom_rot_chw(
    img: &RgbImage,
    cx_frac: f32,
    cy_frac: f32,
    zoom: f32,
    angle_rad: f32,
    target: usize,
) -> Vec<f32> {
    let base_side = (img.w.min(img.h) as f32) * zoom.clamp(0.1, 1.0);
    let cx = cx_frac * img.w as f32;
    let cy = cy_frac * img.h as f32;
    let (sin_a, cos_a) = angle_rad.sin_cos();
    let mut out = vec![0.0f32; 3 * target * target];
    let spatial = target * target;
    let max_x = (img.w.saturating_sub(1)) as f32;
    let max_y = (img.h.saturating_sub(1)) as f32;

    for ty in 0..target {
        let ny = ((ty as f32 + 0.5) / target as f32 - 0.5) * base_side;
        for tx in 0..target {
            let nx = ((tx as f32 + 0.5) / target as f32 - 0.5) * base_side;
            let sx = (cx + cos_a * nx - sin_a * ny).clamp(0.0, max_x);
            let sy = (cy + sin_a * nx + cos_a * ny).clamp(0.0, max_y);
            let ix0 = sx.floor() as usize;
            let iy0 = sy.floor() as usize;
            let ix1 = (ix0 + 1).min(img.w - 1);
            let iy1 = (iy0 + 1).min(img.h - 1);
            let fx = sx - ix0 as f32;
            let fy = sy - iy0 as f32;

            let p00 = (iy0 * img.w + ix0) * 3;
            let p01 = (iy0 * img.w + ix1) * 3;
            let p10 = (iy1 * img.w + ix0) * 3;
            let p11 = (iy1 * img.w + ix1) * 3;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let dst = ty * target + tx;
            for c in 0..3 {
                let v = img.rgb[p00 + c] as f32 * w00
                    + img.rgb[p01 + c] as f32 * w01
                    + img.rgb[p10 + c] as f32 * w10
                    + img.rgb[p11 + c] as f32 * w11;
                out[c * spatial + dst] = v / 255.0;
            }
        }
    }
    out
}

fn inject_mild_occlusion_and_noise(
    frame_chw: &mut [f32],
    size: usize,
    noise_std: f32,
    occ_side_frac: f32,
    mut seed: u64,
) {
    let spatial = size * size;
    let occ_lo = ((0.5 - 0.5 * occ_side_frac) * size as f32) as usize;
    let occ_hi = ((0.5 + 0.5 * occ_side_frac) * size as f32) as usize;
    let mut next_norm = || -> f32 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u1 = (((z ^ (z >> 31)) >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z2 = seed;
        z2 = (z2 ^ (z2 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u2 = (((z2 ^ (z2 >> 31)) >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32
    };
    for y in 0..size {
        for x in 0..size {
            let idx = y * size + x;
            let in_occ = y >= occ_lo && y < occ_hi && x >= occ_lo && x < occ_hi;
            for c in 0..3 {
                let p = c * spatial + idx;
                if in_occ {
                    frame_chw[p] = 0.08;
                } else {
                    frame_chw[p] = (frame_chw[p] + next_norm() * noise_std).clamp(0.0, 1.0);
                }
            }
        }
    }
}

fn sample_box_chw(img: &RgbImage, x0: f32, y0: f32, bw: f32, bh: f32, target: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * target * target];
    let spatial = target * target;
    let max_x = (img.w.saturating_sub(1)) as f32;
    let max_y = (img.h.saturating_sub(1)) as f32;

    for ty in 0..target {
        let sy = (y0 + (ty as f32 + 0.5) * bh / target as f32 - 0.5).clamp(0.0, max_y);
        let iy0 = sy.floor() as usize;
        let iy1 = (iy0 + 1).min(img.h - 1);
        let fy = sy - iy0 as f32;

        for tx in 0..target {
            let sx = (x0 + (tx as f32 + 0.5) * bw / target as f32 - 0.5).clamp(0.0, max_x);
            let ix0 = sx.floor() as usize;
            let ix1 = (ix0 + 1).min(img.w - 1);
            let fx = sx - ix0 as f32;

            let p00 = (iy0 * img.w + ix0) * 3;
            let p01 = (iy0 * img.w + ix1) * 3;
            let p10 = (iy1 * img.w + ix0) * 3;
            let p11 = (iy1 * img.w + ix1) * 3;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let dst_off = ty * target + tx;
            for c in 0..3 {
                let v = img.rgb[p00 + c] as f32 * w00
                    + img.rgb[p01 + c] as f32 * w01
                    + img.rgb[p10 + c] as f32 * w10
                    + img.rgb[p11 + c] as f32 * w11;
                out[c * spatial + dst_off] = v / 255.0;
            }
        }
    }
    out
}

#[cfg(feature = "cli")]
fn load_rgb_image(path: &Path) -> Result<RgbImage, String> {
    let img = image::open(path).map_err(|e| e.to_string())?.to_rgb8();
    Ok(RgbImage {
        w: img.width() as usize,
        h: img.height() as usize,
        rgb: img.into_raw(),
    })
}

#[cfg(not(feature = "cli"))]
fn load_rgb_image(path: &Path) -> Result<RgbImage, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    pure_png::decode_png_rgb(&bytes)
}

#[cfg(not(feature = "cli"))]
mod pure_png {
    use super::RgbImage;

    pub fn decode_png_rgb(data: &[u8]) -> Result<RgbImage, String> {
        const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
        if data.len() < 8 || data[0..8] != SIG {
            return Err("Not a valid PNG file".into());
        }
        let mut pos = 8usize;
        let mut width = 0usize;
        let mut height = 0usize;
        let mut color_type = 0u8;
        let mut palette: Vec<[u8; 3]> = Vec::new();
        let mut idat = Vec::new();

        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &data[pos + 4..pos + 8];
            let cstart = pos + 8;
            let cend = cstart + len;
            if cend + 4 > data.len() {
                return Err("Truncated PNG chunk".into());
            }
            let chunk = &data[cstart..cend];
            match ctype {
                b"IHDR" => {
                    width = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
                    height = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
                    let bit_depth = chunk[8];
                    color_type = chunk[9];
                    let interlace = chunk[12];
                    if bit_depth != 8 || interlace != 0 {
                        return Err(format!("Unsupported PNG bit_depth={bit_depth}, interlace={interlace}"));
                    }
                }
                b"PLTE" => {
                    for p in chunk.chunks_exact(3) {
                        palette.push([p[0], p[1], p[2]]);
                    }
                }
                b"IDAT" => idat.extend_from_slice(chunk),
                b"IEND" => break,
                _ => {}
            }
            pos = cend + 4;
        }

        let bpp = match color_type {
            0 | 3 => 1usize,
            2 => 3usize,
            4 => 2usize,
            6 => 4usize,
            other => return Err(format!("Unsupported PNG color_type {other}")),
        };
        let flg = idat[1];
        let deflate_start = if (flg & 0x20) != 0 { 6 } else { 2 };
        let raw = inflate(&idat[deflate_start..])?;
        let stride = width * bpp;
        let mut recon = vec![0u8; height * stride];
        for y in 0..height {
            let filter = raw[y * (1 + stride)];
            let src = &raw[y * (1 + stride) + 1..y * (1 + stride) + 1 + stride];
            let row_start = y * stride;
            for x in 0..stride {
                let a = if x >= bpp { recon[row_start + x - bpp] } else { 0 };
                let b = if y > 0 { recon[row_start - stride + x] } else { 0 };
                let c = if y > 0 && x >= bpp { recon[row_start - stride + x - bpp] } else { 0 };
                recon[row_start + x] = match filter {
                    0 => src[x],
                    1 => src[x].wrapping_add(a),
                    2 => src[x].wrapping_add(b),
                    3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                    4 => src[x].wrapping_add(paeth(a, b, c)),
                    other => return Err(format!("Unknown PNG filter {other}")),
                };
            }
        }
        let mut rgb = Vec::with_capacity(width * height * 3);
        match color_type {
            2 => rgb.extend_from_slice(&recon),
            6 => for px in recon.chunks_exact(4) { rgb.extend_from_slice(&px[0..3]); },
            0 => for &g in &recon { rgb.extend_from_slice(&[g, g, g]); },
            4 => for px in recon.chunks_exact(2) { rgb.extend_from_slice(&[px[0], px[0], px[0]]); },
            3 => for &idx in &recon { rgb.extend_from_slice(&palette.get(idx as usize).copied().unwrap_or([0, 0, 0])); },
            _ => unreachable!(),
        }
        Ok(RgbImage { w: width, h: height, rgb })
    }

    #[inline]
    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let (a, b, c) = (a as i32, b as i32, c as i32);
        let p = a + b - c;
        let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
        if pa <= pb && pa <= pc { a as u8 } else if pb <= pc { b as u8 } else { c as u8 }
    }

    struct BitReader<'a> { data: &'a [u8], byte_pos: usize, bit_buf: u64, bit_count: u32 }
    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self { Self { data, byte_pos: 0, bit_buf: 0, bit_count: 0 } }
        #[inline]
        fn refill(&mut self) {
            while self.bit_count <= 56 && self.byte_pos < self.data.len() {
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
                self.byte_pos += 1;
                self.bit_count += 8;
            }
        }
        #[inline]
        fn read_bits(&mut self, n: u32) -> Result<u32, String> {
            if n == 0 { return Ok(0); }
            self.refill();
            if self.bit_count < n { return Err("Unexpected EOF in DEFLATE".into()); }
            let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
            self.bit_buf >>= n;
            self.bit_count -= n;
            Ok(val)
        }
        fn align_byte(&mut self) { let rem = self.bit_count % 8; self.bit_buf >>= rem; self.bit_count -= rem; }
        fn read_u16_le(&mut self) -> Result<u16, String> {
            let lo = self.read_bits(8)?;
            let hi = self.read_bits(8)?;
            Ok((lo | (hi << 8)) as u16)
        }
    }

    struct Huffman { max_bits: u32, table: Vec<(u16, u8)> }
    impl Huffman {
        fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
            let max_bits = lengths.iter().copied().max().unwrap_or(0) as u32;
            if max_bits == 0 { return Ok(Self { max_bits: 1, table: vec![(0, 0); 2] }); }
            let mut bl_count = [0u32; 16];
            for &l in lengths { if l > 0 { bl_count[l as usize] += 1; } }
            let mut next_code = [0u32; 16];
            let mut code = 0u32;
            for bits in 1..=max_bits as usize {
                code = (code + bl_count[bits - 1]) << 1;
                next_code[bits] = code;
            }
            let table_size = 1usize << max_bits;
            let mut table = vec![(0u16, 0u8); table_size];
            for (sym, &len) in lengths.iter().enumerate() {
                if len == 0 { continue; }
                let l = len as u32;
                let c = next_code[len as usize];
                next_code[len as usize] += 1;
                let rev = c.reverse_bits() >> (32 - l);
                let step = 1usize << l;
                let mut idx = rev as usize;
                while idx < table_size { table[idx] = (sym as u16, len); idx += step; }
            }
            Ok(Self { max_bits, table })
        }
        #[inline]
        fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
            br.refill();
            let peek = (br.bit_buf & ((1u64 << self.max_bits) - 1)) as usize;
            let (sym, len) = self.table[peek];
            if len == 0 || (len as u32) > br.bit_count { return Err("Invalid Huffman code".into()); }
            br.bit_buf >>= len as u32;
            br.bit_count -= len as u32;
            Ok(sym)
        }
    }

    fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
        const LEN_BASE: [usize; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
        const LEN_EXTRA: [u32; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
        const DIST_BASE: [usize; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
        const DIST_EXTRA: [u32; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
        const CL_ORDER: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];
        let mut br = BitReader::new(data);
        let mut out = Vec::new();
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    br.align_byte();
                    let len = br.read_u16_le()? as usize;
                    let _nlen = br.read_u16_le()?;
                    for _ in 0..len { out.push(br.read_bits(8)? as u8); }
                }
                1 | 2 => {
                    let (lh, dh) = if btype == 1 {
                        let mut ll = [0u8; 288];
                        ll[0..144].fill(8); ll[144..256].fill(9); ll[256..280].fill(7); ll[280..288].fill(8);
                        (Huffman::from_lengths(&ll)?, Huffman::from_lengths(&[5u8; 32])?)
                    } else {
                        let hlit = br.read_bits(5)? as usize + 257;
                        let hdist = br.read_bits(5)? as usize + 1;
                        let hclen = br.read_bits(4)? as usize + 4;
                        let mut cl_lens = [0u8; 19];
                        for i in 0..hclen { cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8; }
                        let cl_huff = Huffman::from_lengths(&cl_lens)?;
                        let mut lens = Vec::with_capacity(hlit + hdist);
                        while lens.len() < hlit + hdist {
                            match cl_huff.decode(&mut br)? {
                                s @ 0..=15 => lens.push(s as u8),
                                16 => { let prev = *lens.last().unwrap(); let rep = br.read_bits(2)? as usize + 3; lens.extend(std::iter::repeat_n(prev, rep)); }
                                17 => { let rep = br.read_bits(3)? as usize + 3; lens.extend(std::iter::repeat_n(0u8, rep)); }
                                18 => { let rep = br.read_bits(7)? as usize + 11; lens.extend(std::iter::repeat_n(0u8, rep)); }
                                s => return Err(format!("Bad code-length symbol {s}")),
                            }
                        }
                        (Huffman::from_lengths(&lens[..hlit])?, Huffman::from_lengths(&lens[hlit..hlit + hdist])?)
                    };
                    loop {
                        let sym = lh.decode(&mut br)?;
                        if sym < 256 { out.push(sym as u8); }
                        else if sym == 256 { break; }
                        else {
                            let lidx = (sym - 257) as usize;
                            let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                            let dsym = dh.decode(&mut br)? as usize;
                            let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                            for _ in 0..length { let b = out[out.len() - dist]; out.push(b); }
                        }
                    }
                }
                _ => return Err(format!("Invalid DEFLATE btype {btype}")),
            }
            if bfinal != 0 { break; }
        }
        Ok(out)
    }
}
