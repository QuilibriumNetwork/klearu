//! Comprehensive CPU-only unit tests for the Rectified-Flow continuous-latent
//! image transformer (`flow` module).

use rand::{Rng, SeedableRng};

use crate::flow::backward::{
    build_rectified_flow_targets, flow_backward, flow_backward_with_aux, flow_forward_train,
    flow_train_step, flow_train_step_with_aux, pair_noise_sinkhorn_ot, repa_cosine_loss_and_grad,
    sample_standard_normal, FlowAuxConfig, FlowBatchInput,
};
use crate::flow::checkpoint::{
    load_flow_with_optimizer, save_flow_with_optimizer, FlowDataset,
};
use crate::flow::model::{
    patchify_latents, unpatchify_latents, FlowConfig, FlowImageTransformer,
};
use crate::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowEma, FlowGradients};
use crate::flow::sample::{
    eval_velocity_cfg, flow_time_schedule, sample_flow_latents, FlowSampleConfig, OdeSolver,
};
use crate::jepa::{SigRegEtfConfig, SigRegEtfLoss};
use crate::optim::{LrSchedule, OptimizerKind};

fn tiny_flow_config() -> FlowConfig {
    FlowConfig {
        latent_channels: 2,
        latent_h: 4,
        latent_w: 4,
        patch_size: 2, // 2x2 grid = 4 image tokens, patch_dim = 2 * 2 * 2 = 8
        text_dim: 6,
        max_text_tokens: 8,
        hidden_size: 16,
        num_layers: 2,
        num_heads: 2, // head_dim = 8 (divisible by 4 for 2D RoPE)
        mlp_intermediate: 24,
        time_embed_dim: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        vae_scaling_factor: 0.18215,
        ..FlowConfig::pilot()
    }
}

/// Perturb AdaLN-Zero / zero-initialized tensors slightly so EVERY parameter in
/// the model has a non-zero analytical gradient on step 0 for finite-difference testing.
fn init_nonzero_for_grad_check(cfg: FlowConfig, seed: u64) -> FlowImageTransformer {
    let mut model = FlowImageTransformer::from_config(cfg).unwrap();
    model.init_weights(seed);
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A);
    let fill = |buf: &mut [f32], rng: &mut rand::rngs::StdRng, scale: f32| {
        for v in buf.iter_mut() {
            *v = rng.gen_range(-scale..scale);
        }
    };
    fill(&mut model.shared_adaln.weight, &mut rng, 0.25);
    fill(model.shared_adaln.bias.as_mut().unwrap(), &mut rng, 0.25);
    fill(&mut model.final_adaln.weight, &mut rng, 0.25);
    fill(model.final_adaln.bias.as_mut().unwrap(), &mut rng, 0.25);
    fill(&mut model.patch_out.weight, &mut rng, 0.25);
    fill(model.patch_out.bias.as_mut().unwrap(), &mut rng, 0.25);
    fill(model.patch_in.bias.as_mut().unwrap(), &mut rng, 0.15);
    fill(model.text_in.bias.as_mut().unwrap(), &mut rng, 0.15);
    fill(model.pooled_in.bias.as_mut().unwrap(), &mut rng, 0.15);
    fill(model.t_mlp1.bias.as_mut().unwrap(), &mut rng, 0.15);
    fill(model.t_mlp2.bias.as_mut().unwrap(), &mut rng, 0.15);
    for blk in &mut model.blocks {
        fill(&mut blk.adaln_bias, &mut rng, 0.25);
        for g in &mut blk.q_norm.gamma {
            *g = rng.gen_range(0.7..1.3);
        }
        for g in &mut blk.k_norm.gamma {
            *g = rng.gen_range(0.7..1.3);
        }
    }
    for g in &mut model.text_in_norm.gamma {
        *g = rng.gen_range(0.7..1.3);
    }
    model
}

#[test]
fn patchify_unpatchify_roundtrip() {
    for &p in &[1_usize, 2] {
        let mut cfg = tiny_flow_config();
        cfg.patch_size = p;
        let batch = 2;
        let n = batch * cfg.latent_channels * cfg.latent_h * cfg.latent_w;
        let input: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 3.0).collect();
        let patches = patchify_latents(&cfg, &input, batch).unwrap();
        assert_eq!(patches.len(), batch * cfg.num_image_tokens() * cfg.patch_dim());
        let back = unpatchify_latents(&cfg, &patches, batch).unwrap();
        assert_eq!(input, back, "roundtrip failed for patch_size={p}");
    }
}

#[test]
fn finite_difference_gradients_all_parameters() {
    let cfg = tiny_flow_config();
    let mut model = init_nonzero_for_grad_check(cfg.clone(), 1234);

    let batch = 2;
    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    let mut rng = rand::rngs::StdRng::seed_from_u64(777);
    let x_t: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let ref_lat: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let timesteps = vec![0.27_f32, 0.73_f32];
    // Mix kept (b=0) and dropped (b=1) so BOTH normal text/pooled AND null embeddings get grads!
    let drop_mask = vec![false, true];

    let cache = flow_forward_train(
        &model,
        &x_t,
        &timesteps,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        batch,
        l_text,
    )
    .unwrap();

    let mut grad = FlowGradients::zeros_for(&model);
    let _loss = flow_backward(
        &model,
        &cache,
        &x_t,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        &v_target,
        &mut grad,
    )
    .unwrap();

    let eval_loss = |m: &FlowImageTransformer| -> f64 {
        let v = m
            .forward(
                &x_t,
                &timesteps,
                &text_cond,
                &pooled_cond,
                &drop_mask,
                Some(&ref_lat),
                batch,
                l_text,
            )
            .unwrap();
        v.iter()
            .zip(v_target.iter())
            .map(|(&p, &t)| ((p - t) as f64).powi(2))
            .sum::<f64>()
            / v.len() as f64
    };

    let eps = 1e-3_f32;

    // Helper: check several coordinates of a named parameter vector against central finite differences.
    macro_rules! check_param {
        ($name:expr, $param:expr, $analyt:expr) => {{
            let len = $param.len();
            let step = (len / 5).max(1);
            let mut max_abs = 0.0_f64;
            let mut max_rel = 0.0_f64;
            let mut max_mag = 0.0_f64;
            for idx in (0..len).step_by(step).take(6) {
                let orig = $param[idx];
                $param[idx] = orig + eps;
                let lp = eval_loss(&model);
                $param[idx] = orig - eps;
                let lm = eval_loss(&model);
                $param[idx] = orig;

                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = $analyt[idx] as f64;
                let abs_err = (num - ana).abs();
                let denom = num.abs().max(ana.abs()).max(1e-4);
                let rel_err = abs_err / denom;
                max_abs = max_abs.max(abs_err);
                max_rel = max_rel.max(rel_err);
                max_mag = max_mag.max(ana.abs());
                assert!(
                    abs_err < 2e-3 || rel_err < 2e-2,
                    "grad mismatch in {}[{idx}]: analytical={ana:.6}, numerical={num:.6}, abs={abs_err:.6}, rel={rel_err:.6}",
                    $name
                );
            }
            assert!(
                max_mag > 1e-6,
                "parameter {} unexpectedly received near-zero gradient ({max_mag:.3e})",
                $name
            );
        }};
    }

    check_param!("patch_in.weight", model.patch_in.weight, grad.patch_in.weight);
    check_param!(
        "patch_in.bias",
        model.patch_in.bias.as_mut().unwrap(),
        grad.patch_in.bias.as_ref().unwrap()
    );
    check_param!("ref_type_embed", model.ref_type_embed, grad.ref_type_embed);
    check_param!("text_in.weight", model.text_in.weight, grad.text_in.weight);
    check_param!(
        "text_in.bias",
        model.text_in.bias.as_mut().unwrap(),
        grad.text_in.bias.as_ref().unwrap()
    );
    check_param!(
        "text_in_norm.gamma",
        model.text_in_norm.gamma,
        grad.text_in_norm_gamma
    );
    check_param!("null_text_embed", model.null_text_embed, grad.null_text_embed);
    check_param!("pooled_in.weight", model.pooled_in.weight, grad.pooled_in.weight);
    check_param!(
        "pooled_in.bias",
        model.pooled_in.bias.as_mut().unwrap(),
        grad.pooled_in.bias.as_ref().unwrap()
    );
    check_param!(
        "null_pooled_embed",
        model.null_pooled_embed,
        grad.null_pooled_embed
    );
    check_param!("t_mlp1.weight", model.t_mlp1.weight, grad.t_mlp1.weight);
    check_param!(
        "t_mlp1.bias",
        model.t_mlp1.bias.as_mut().unwrap(),
        grad.t_mlp1.bias.as_ref().unwrap()
    );
    check_param!("t_mlp2.weight", model.t_mlp2.weight, grad.t_mlp2.weight);
    check_param!(
        "t_mlp2.bias",
        model.t_mlp2.bias.as_mut().unwrap(),
        grad.t_mlp2.bias.as_ref().unwrap()
    );
    check_param!(
        "shared_adaln.weight",
        model.shared_adaln.weight,
        grad.shared_adaln.weight
    );
    check_param!(
        "shared_adaln.bias",
        model.shared_adaln.bias.as_mut().unwrap(),
        grad.shared_adaln.bias.as_ref().unwrap()
    );
    for l in 0..cfg.num_layers {
        check_param!(
            format!("blk.{l}.adaln_bias"),
            model.blocks[l].adaln_bias,
            grad.blocks[l].adaln_bias
        );
        check_param!(
            format!("blk.{l}.qkv_proj.weight"),
            model.blocks[l].qkv_proj.weight,
            grad.blocks[l].qkv_proj.weight
        );
        check_param!(
            format!("blk.{l}.q_norm.gamma"),
            model.blocks[l].q_norm.gamma,
            grad.blocks[l].q_norm_gamma
        );
        check_param!(
            format!("blk.{l}.k_norm.gamma"),
            model.blocks[l].k_norm.gamma,
            grad.blocks[l].k_norm_gamma
        );
        check_param!(
            format!("blk.{l}.o_proj.weight"),
            model.blocks[l].o_proj.weight,
            grad.blocks[l].o_proj.weight
        );
        check_param!(
            format!("blk.{l}.mlp_gu.weight"),
            model.blocks[l].mlp_gu.weight,
            grad.blocks[l].mlp_gu.weight
        );
        check_param!(
            format!("blk.{l}.mlp_down.weight"),
            model.blocks[l].mlp_down.weight,
            grad.blocks[l].mlp_down.weight
        );
    }
    check_param!(
        "final_adaln.weight",
        model.final_adaln.weight,
        grad.final_adaln.weight
    );
    check_param!(
        "final_adaln.bias",
        model.final_adaln.bias.as_mut().unwrap(),
        grad.final_adaln.bias.as_ref().unwrap()
    );
    check_param!("patch_out.weight", model.patch_out.weight, grad.patch_out.weight);
    check_param!(
        "patch_out.bias",
        model.patch_out.bias.as_mut().unwrap(),
        grad.patch_out.bias.as_ref().unwrap()
    );
}

#[test]
fn batched_equals_unbatched_forward_and_backward() {
    let cfg = tiny_flow_config();
    let model = init_nonzero_for_grad_check(cfg.clone(), 4242);

    let batch = 3;
    let l_text = 4;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;
    let per_lat = n_img * pd;
    let per_txt = l_text * td;

    let mut rng = rand::rngs::StdRng::seed_from_u64(9001);
    let x_t: Vec<f32> = (0..batch * per_lat).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let ref_lat: Vec<f32> = (0..batch * per_lat).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * per_lat).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * per_txt).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let timesteps = vec![0.15, 0.55, 0.85];
    let drop_mask = vec![false, true, false];

    // Single B=3 forward + backward
    let cache_b = flow_forward_train(
        &model,
        &x_t,
        &timesteps,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        batch,
        l_text,
    )
    .unwrap();
    let mut grad_b = FlowGradients::zeros_for(&model);
    let loss_b = flow_backward(
        &model,
        &cache_b,
        &x_t,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        &v_target,
        &mut grad_b,
    )
    .unwrap();

    // Three B=1 passes accumulated & divided by 3
    let mut grad_1 = FlowGradients::zeros_for(&model);
    let mut v_pred_1 = Vec::with_capacity(batch * per_lat);
    let mut loss_1 = 0.0_f32;
    for b in 0..batch {
        let xt_i = &x_t[b * per_lat..(b + 1) * per_lat];
        let rf_i = &ref_lat[b * per_lat..(b + 1) * per_lat];
        let vt_i = &v_target[b * per_lat..(b + 1) * per_lat];
        let tx_i = &text_cond[b * per_txt..(b + 1) * per_txt];
        let po_i = &pooled_cond[b * td..(b + 1) * td];
        let c = flow_forward_train(
            &model,
            xt_i,
            &[timesteps[b]],
            tx_i,
            po_i,
            &[drop_mask[b]],
            Some(rf_i),
            1,
            l_text,
        )
        .unwrap();
        v_pred_1.extend_from_slice(&c.v_pred);
        loss_1 += flow_backward(
            &model,
            &c,
            xt_i,
            tx_i,
            po_i,
            &[drop_mask[b]],
            Some(rf_i),
            vt_i,
            &mut grad_1,
        )
        .unwrap()
            / batch as f32;
    }
    grad_1.average_and_clip(batch as f32, 0.0);

    assert!(
        (loss_b - loss_1).abs() < 1e-5,
        "batched loss {loss_b} != unbatched avg loss {loss_1}"
    );
    for (i, (&vb, &v1)) in cache_b.v_pred.iter().zip(v_pred_1.iter()).enumerate() {
        assert!((vb - v1).abs() < 1e-5, "v_pred[{i}] mismatch: {vb} vs {v1}");
    }

    let mut flat_b = Vec::new();
    let mut flat_1 = Vec::new();
    grad_b.for_each_slice(|s| flat_b.extend_from_slice(s));
    grad_1.for_each_slice(|s| flat_1.extend_from_slice(s));
    assert_eq!(flat_b.len(), flat_1.len());
    for (i, (&gb, &g1)) in flat_b.iter().zip(flat_1.iter()).enumerate() {
        assert!((gb - g1).abs() < 2e-5, "grad[{i}] mismatch: {gb} vs {g1}");
    }
}

#[test]
fn cfg_batched_b2_matches_two_b1_passes() {
    let cfg = tiny_flow_config();
    let model = init_nonzero_for_grad_check(cfg.clone(), 5151);

    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    let mut rng = rand::rngs::StdRng::seed_from_u64(808);
    let x: Vec<f32> = (0..n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let ref_p: Vec<f32> = (0..n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text: Vec<f32> = (0..l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled: Vec<f32> = (0..td).map(|_| rng.gen_range(-1.0..1.0)).collect();

    let cfg_scale = 4.5_f32;
    let sc = FlowSampleConfig {
        steps: 5,
        cfg_scale,
        time_shift: 1.0,
        solver: OdeSolver::Euler,
        seed: 7,
        unconditional: false,
    };
    let v_batched = eval_velocity_cfg(&model, &x, 0.42, &text, &pooled, l_text, Some(&ref_p), &sc).unwrap();

    let vc = model.forward(&x, &[0.42], &text, &pooled, &[false], Some(&ref_p), 1, l_text).unwrap();
    let vu = model.forward(&x, &[0.42], &text, &pooled, &[true], Some(&ref_p), 1, l_text).unwrap();

    for i in 0..x.len() {
        let expected = vu[i] + cfg_scale * (vc[i] - vu[i]);
        assert!(
            (v_batched[i] - expected).abs() < 1e-5,
            "CFG mismatch at {i}: batched={} vs two-pass={expected}",
            v_batched[i]
        );
    }

    // Also verify SD3/Flux time shift direction: shift > 1 keeps mid-t smaller (more steps near noise t=0).
    let s_uni = flow_time_schedule(4, 1.0);
    let s_shift = flow_time_schedule(4, 3.0);
    assert_eq!(s_uni[0], 0.0);
    assert_eq!(s_uni[4], 1.0);
    assert_eq!(s_shift[0], 0.0);
    assert_eq!(s_shift[4], 1.0);
    assert!(
        s_shift[2] < s_uni[2],
        "shift > 1 should concentrate steps near t=0 (got shift mid={} vs uni mid={})",
        s_shift[2],
        s_uni[2]
    );
}

#[test]
fn adamw_weight_decay_policy_and_ema() {
    let cfg = tiny_flow_config();
    let mut model = init_nonzero_for_grad_check(cfg, 99);
    model.patch_in.weight.fill(1.0);
    model.patch_in.bias.as_mut().unwrap().fill(1.0);
    model.ref_type_embed.fill(1.0);
    model.null_text_embed.fill(1.0);
    model.null_pooled_embed.fill(1.0);
    model.text_in_norm.gamma.fill(1.0);
    model.blocks[0].adaln_bias.fill(1.0);
    model.blocks[0].qkv_proj.weight.fill(1.0);
    model.blocks[0].q_norm.gamma.fill(1.0);
    model.patch_out.weight.fill(1.0);

    let mut ema = FlowEma::new(&model, 0.99);
    let mut opt = FlowAdamW::new(
        &model,
        FlowAdamWConfig {
            lr: 0.1,
            weight_decay: 0.5,
            ..Default::default()
        },
    );
    let grad = FlowGradients::zeros_for(&model);
    opt.step(&mut model, &grad);

    // 2D linear weights MUST decay.
    assert!(model.patch_in.weight[0] < 1.0);
    assert!(model.blocks[0].qkv_proj.weight[0] < 1.0);
    assert!(model.patch_out.weight[0] < 1.0);
    // Biases, norms, adaln_bias, and embeddings MUST NOT decay.
    assert!((model.patch_in.bias.as_ref().unwrap()[0] - 1.0).abs() < 1e-7);
    assert!((model.ref_type_embed[0] - 1.0).abs() < 1e-7);
    assert!((model.null_text_embed[0] - 1.0).abs() < 1e-7);
    assert!((model.null_pooled_embed[0] - 1.0).abs() < 1e-7);
    assert!((model.text_in_norm.gamma[0] - 1.0).abs() < 1e-7);
    assert!((model.blocks[0].adaln_bias[0] - 1.0).abs() < 1e-7);
    assert!((model.blocks[0].q_norm.gamma[0] - 1.0).abs() < 1e-7);

    // EMA update smoothly moves shadow toward updated model.
    ema.update(&model);
    assert_eq!(ema.updates, 1);
    assert!(ema.shadow.patch_in.weight[0] < 1.0);
    assert!(ema.shadow.patch_in.weight[0] > model.patch_in.weight[0]);
}

#[test]
fn overfit_and_ode_generation_recovers_conditioned_classes() {
    let cfg = FlowConfig {
        latent_channels: 2,
        latent_h: 2,
        latent_w: 2,
        patch_size: 1, // 4 tokens, patch_dim = 2
        text_dim: 8,
        max_text_tokens: 4,
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4, // head_dim = 8
        mlp_intermediate: 64,
        time_embed_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        vae_scaling_factor: 1.0,
        ..FlowConfig::pilot()
    };

    let mut model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
    model.init_weights(7);
    let mut ema = FlowEma::new(&model, 0.95);
    let mut opt = FlowAdamW::new(
        &model,
        FlowAdamWConfig {
            lr: 5e-3,
            weight_decay: 0.0,
            clip_norm: 2.0,
            ..Default::default()
        },
    );
    let mut grad = FlowGradients::zeros_for(&model);

    let l_text = 2;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    // Class A: +1.5 latent, positive text/pooled; Class B: -1.5 latent, negative text/pooled.
    let target_a = vec![1.5_f32; n_img * pd];
    let target_b = vec![-1.5_f32; n_img * pd];
    let text_a = vec![1.0_f32; l_text * td];
    let text_b = vec![-1.0_f32; l_text * td];
    let pool_a = vec![1.0_f32; td];
    let pool_b = vec![-1.0_f32; td];

    let mut x1_batch = Vec::with_capacity(2 * n_img * pd);
    x1_batch.extend_from_slice(&target_a);
    x1_batch.extend_from_slice(&target_b);

    let mut text_batch = Vec::with_capacity(2 * l_text * td);
    text_batch.extend_from_slice(&text_a);
    text_batch.extend_from_slice(&text_b);

    let mut pool_batch = Vec::with_capacity(2 * td);
    pool_batch.extend_from_slice(&pool_a);
    pool_batch.extend_from_slice(&pool_b);

    // Measure initial fixed-noise MSE before training.
    let eval_fixed_mse = |m: &FlowImageTransformer| -> f32 {
        let mut erng = rand::rngs::StdRng::seed_from_u64(31415);
        let noise = sample_standard_normal(x1_batch.len(), &mut erng);
        let ts = [0.3_f32, 0.7_f32];
        let (xt, vt) = build_rectified_flow_targets(&x1_batch, &noise, &ts, 2);
        let vp = m
            .forward(&xt, &ts, &text_batch, &pool_batch, &[false, false], None, 2, l_text)
            .unwrap();
        vp.iter()
            .zip(vt.iter())
            .map(|(&p, &t)| (p - t).powi(2))
            .sum::<f32>()
            / vp.len() as f32
    };

    let init_mse = eval_fixed_mse(&model);
    let mut rng = rand::rngs::StdRng::seed_from_u64(2026);
    for step in 0..140 {
        // 15% CFG dropout so CFG sampling has a trained unconditional branch too.
        let drop_mask = [step % 7 == 0, step % 7 == 3];
        let input = FlowBatchInput {
            x1_clean: &x1_batch,
            text_cond: &text_batch,
            pooled_cond: &pool_batch,
            drop_mask: &drop_mask,
            ref_latents: None,
            batch: 2,
            l_text,
        };
        flow_train_step(&mut model, &mut opt, Some(&mut ema), &mut grad, &input, &mut rng).unwrap();
    }
    let final_mse = eval_fixed_mse(&model);
    assert!(
        final_mse < init_mse * 0.2,
        "Rectified-Flow MSE failed to converge: init={init_mse:.4} -> final={final_mse:.4}"
    );

    // Sample from pure noise via Heun & Euler with CFG and verify class separation!
    let target_a_nchw = unpatchify_latents(&cfg, &target_a, 1).unwrap();
    let target_b_nchw = unpatchify_latents(&cfg, &target_b, 1).unwrap();
    let l2 = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    };

    for solver in [OdeSolver::Euler, OdeSolver::Heun] {
        let sc = FlowSampleConfig {
            steps: 12,
            cfg_scale: 2.0,
            time_shift: 1.0,
            solver,
            seed: 55,
            unconditional: false,
        };
        let gen_a = sample_flow_latents(&model, &text_a, &pool_a, l_text, None, &sc).unwrap();
        let gen_b = sample_flow_latents(&model, &text_b, &pool_b, l_text, None, &sc).unwrap();

        let da_to_a = l2(&gen_a, &target_a_nchw);
        let da_to_b = l2(&gen_a, &target_b_nchw);
        let db_to_b = l2(&gen_b, &target_b_nchw);
        let db_to_a = l2(&gen_b, &target_a_nchw);
        assert!(
            da_to_a < da_to_b * 0.5 && db_to_b < db_to_a * 0.5,
            "ODE ({solver:?}) failed to separate conditioned classes: d(A->A)={da_to_a:.3}, d(A->B)={da_to_b:.3}, d(B->B)={db_to_b:.3}, d(B->A)={db_to_a:.3}"
        );
    }
}

#[test]
fn checkpoint_ema_optimizer_and_dataset_roundtrip() {
    let cfg = tiny_flow_config();
    let mut model = init_nonzero_for_grad_check(cfg.clone(), 31337);
    let mut ema = FlowEma::new(&model, 0.995);
    let sched = LrSchedule::Cosine {
        base_lr: 3e-4,
        min_lr: 3e-5,
        warmup_steps: 10,
        total_steps: 100,
    };
    let mut opt = FlowAdamW::with_schedule(&model, FlowAdamWConfig::default(), sched.clone());
    let mut grad = FlowGradients::zeros_for(&model);

    // Build and save/reload synthetic FlowDataset (including ref_latents).
    let ds = FlowDataset::synthetic_classes(&cfg, 8, 3, true, 99);
    let tmp_dir = std::env::temp_dir().join(format!(
        "klearu_flow_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let ds_path = tmp_dir.join("synth_ds.safetensors");
    ds.save(&ds_path).unwrap();
    let ds2 = FlowDataset::load(&ds_path).unwrap();
    assert_eq!(ds.num_examples, ds2.num_examples);
    assert_eq!(ds.latents, ds2.latents);
    assert_eq!(ds.text_embeds, ds2.text_embeds);
    assert_eq!(ds.pooled_embeds, ds2.pooled_embeds);
    assert_eq!(ds.ref_latents, ds2.ref_latents);

    // Run 2 training steps so optimizer moments & EMA updates are non-zero.
    let (x1, text, pooled, ref_p) = ds2.gather_batch(&cfg, &[0, 1], &[false, true]).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    for _ in 0..2 {
        let input = FlowBatchInput {
            x1_clean: &x1,
            text_cond: &text,
            pooled_cond: &pooled,
            drop_mask: &[false, true],
            ref_latents: ref_p.as_deref(),
            batch: 2,
            l_text: ds2.l_text,
        };
        flow_train_step(&mut model, &mut opt, Some(&mut ema), &mut grad, &input, &mut rng).unwrap();
    }

    // Save model + EMA + optimizer atomically, then reload and verify bit-for-bit equality.
    let ckpt_path = tmp_dir.join("flow_ckpt.safetensors");
    save_flow_with_optimizer(&model, Some(&ema), &opt, &ckpt_path).unwrap();
    let (m2, ema2_opt, opt2) =
        load_flow_with_optimizer(&ckpt_path, FlowAdamWConfig::default(), LrSchedule::Constant)
            .unwrap();
    let ema2 = ema2_opt.expect("EMA should be restored");

    assert_eq!(m2.config, model.config);
    assert_eq!(ema2.updates, ema.updates);
    assert!((ema2.decay - ema.decay).abs() < 1e-6);
    assert_eq!(opt2.step, opt.step);
    assert_eq!(opt2.schedule, opt.schedule);
    assert_eq!(opt2.m.patch_in.weight, opt.m.patch_in.weight);
    assert_eq!(opt2.v.blocks[1].mlp_down.weight, opt.v.blocks[1].mlp_down.weight);

    // Verify identical forward predictions on both raw and EMA models.
    let v_orig = model
        .forward(&x1, &[0.4, 0.6], &text, &pooled, &[false, true], ref_p.as_deref(), 2, ds2.l_text)
        .unwrap();
    let v_load = m2
        .forward(&x1, &[0.4, 0.6], &text, &pooled, &[false, true], ref_p.as_deref(), 2, ds2.l_text)
        .unwrap();
    assert_eq!(v_orig, v_load);

    let ve_orig = ema
        .shadow
        .forward(&x1, &[0.4, 0.6], &text, &pooled, &[false, true], ref_p.as_deref(), 2, ds2.l_text)
        .unwrap();
    let ve_load = ema2
        .shadow
        .forward(&x1, &[0.4, 0.6], &text, &pooled, &[false, true], ref_p.as_deref(), 2, ds2.l_text)
        .unwrap();
    assert_eq!(ve_orig, ve_load);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn flow_legacy_config_defaults_exotic_fields() {
    let mut json = serde_json::to_value(tiny_flow_config()).unwrap();
    let obj = json.as_object_mut().unwrap();
    obj.remove("mlp_type");
    obj.remove("cayley_rotor_rank");
    obj.remove("ldr_proj_rank");
    obj.remove("wy_precond_rank");
    obj.remove("tropical_attn_topk");
    let parsed: FlowConfig = serde_json::from_value(json).unwrap();
    assert_eq!(parsed.mlp_type, crate::flow::model::ExoticMlpType::SwiGlu);
    assert_eq!(parsed.cayley_rotor_rank, 0);
    assert_eq!(parsed.ldr_proj_rank, 0);
    assert_eq!(parsed.wy_precond_rank, 0);
    assert_eq!(parsed.tropical_attn_topk, 0);
}

#[test]
fn flow_exotic_etf_cayley_ldr_grad_ema_checkpoint_and_sample() {
    use crate::flow::model::ExoticMlpType;

    let mut cfg = tiny_flow_config();
    let dense_params = FlowImageTransformer::from_config(cfg.clone()).unwrap().param_count();

    cfg.mlp_type = ExoticMlpType::ZeroWeightEtf { num_bases: 4, top_k: 0 };
    cfg.cayley_rotor_rank = 2;
    cfg.ldr_proj_rank = 2;

    let mut model = init_nonzero_for_grad_check(cfg.clone(), 4242);
    assert!(
        model.param_count() < dense_params,
        "Flow ETF+LDR should compress params: exotic={} vs dense={}",
        model.param_count(),
        dense_params
    );

    let batch = 2;
    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    let mut rng = rand::rngs::StdRng::seed_from_u64(888);
    let x_t: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let timesteps = vec![0.31_f32, 0.72_f32];
    let drop_mask = vec![false, true];

    // 1. Finite-difference gradient check on ETF, CayleyRotor, and LDR parameters.
    let cache = flow_forward_train(
        &model, &x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text,
    )
    .unwrap();
    let mut grad = FlowGradients::zeros_for(&model);
    let _ = flow_backward(
        &model, &cache, &x_t, &text_cond, &pooled_cond, &drop_mask, None, &v_target, &mut grad,
    )
    .unwrap();

    let eval_loss = |m: &FlowImageTransformer| -> f64 {
        let v = m
            .forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text)
            .unwrap();
        v.iter()
            .zip(v_target.iter())
            .map(|(&p, &t)| ((p - t) as f64).powi(2))
            .sum::<f64>()
            / v.len() as f64
    };
    let eps = 1e-3_f32;
    macro_rules! check_fd {
        ($name:expr, $slice:expr, $analyt:expr) => {{
            let len = $slice.len();
            let step = (len / 4).max(1);
            let mut max_mag = 0.0_f64;
            for idx in (0..len).step_by(step).take(4) {
                let orig = $slice[idx];
                $slice[idx] = orig + eps;
                let lp = eval_loss(&model);
                $slice[idx] = orig - eps;
                let lm = eval_loss(&model);
                $slice[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = $analyt[idx] as f64;
                let abs_err = (num - ana).abs();
                let rel_err = abs_err / num.abs().max(ana.abs()).max(1e-4);
                max_mag = max_mag.max(ana.abs());
                assert!(
                    abs_err < 2e-3 || rel_err < 2e-2,
                    "Flow FD mismatch {}[{idx}]: ana={ana:.6}, num={num:.6}",
                    $name
                );
            }
            assert!(max_mag > 1e-6, "Flow {} got near-zero grad", $name);
        }};
    }
    check_fd!("blk0.etf.gate_scale", model.blocks[0].etf_mlp.as_mut().unwrap().gate_scale_mut(), &grad.blocks[0].etf_mlp.as_ref().unwrap().d_gate_scale);
    check_fd!("blk0.etf.gate_bias", model.blocks[0].etf_mlp.as_mut().unwrap().gate_bias_mut(), &grad.blocks[0].etf_mlp.as_ref().unwrap().d_gate_bias);
    check_fd!("blk0.etf.out_scale", model.blocks[0].etf_mlp.as_mut().unwrap().out_scale_mut(), &grad.blocks[0].etf_mlp.as_ref().unwrap().d_out_scale);
    check_fd!("blk0.cayley.u", model.blocks[0].cayley_rotor.as_mut().unwrap().u, grad.blocks[0].cayley_du.as_ref().unwrap());
    check_fd!("blk0.cayley.v", model.blocks[0].cayley_rotor.as_mut().unwrap().v, grad.blocks[0].cayley_dv.as_ref().unwrap());
    check_fd!("blk0.ldr.g", model.blocks[0].o_proj_ldr.as_mut().unwrap().g_mut(), grad.blocks[0].o_proj_ldr_dg.as_ref().unwrap());
    check_fd!("blk0.ldr.h", model.blocks[0].o_proj_ldr.as_mut().unwrap().h_mut(), grad.blocks[0].o_proj_ldr_dh.as_ref().unwrap());

    // 2. AdamW weight decay policy: ETF & Cayley NOT decayed, LDR IS decayed.
    {
        let mut wd_m = model.clone();
        wd_m.blocks[0].etf_mlp.as_mut().unwrap().gate_scale_mut().fill(1.0);
        wd_m.blocks[0].cayley_rotor.as_mut().unwrap().u.fill(1.0);
        wd_m.blocks[0].o_proj_ldr.as_mut().unwrap().g_mut().fill(1.0);
        let mut opt_wd = FlowAdamW::new(
            &wd_m,
            FlowAdamWConfig { lr: 0.1, weight_decay: 0.5, ..Default::default() },
        );
        let zero_g = FlowGradients::zeros_for(&wd_m);
        opt_wd.step(&mut wd_m, &zero_g);
        assert!((wd_m.blocks[0].etf_mlp.as_ref().unwrap().gate_scale()[0] - 1.0).abs() < 1e-7);
        assert!((wd_m.blocks[0].cayley_rotor.as_ref().unwrap().u[0] - 1.0).abs() < 1e-7);
        assert!(wd_m.blocks[0].o_proj_ldr.as_ref().unwrap().g()[0] < 1.0);
    }

    // 3. FlowAdamW + FlowEma steps + checkpoint round-trip + Heun/Euler ODE sampling.
    let mut ema = FlowEma::new(&model, 0.99);
    let mut opt = FlowAdamW::new(&model, FlowAdamWConfig { lr: 2e-3, ..Default::default() });
    let input = FlowBatchInput {
        x1_clean: &x_t,
        text_cond: &text_cond,
        pooled_cond: &pooled_cond,
        drop_mask: &drop_mask,
        ref_latents: None,
        batch,
        l_text,
    };
    for _ in 0..3 {
        flow_train_step(&mut model, &mut opt, Some(&mut ema), &mut grad, &input, &mut rng).unwrap();
    }

    let ckpt = std::env::temp_dir().join(format!(
        "klearu_flow_exotic_etf_{}.safetensors",
        std::process::id()
    ));
    save_flow_with_optimizer(&model, Some(&ema), &opt, &ckpt).unwrap();
    let (m2, ema2_opt, opt2) =
        load_flow_with_optimizer(&ckpt, FlowAdamWConfig::default(), LrSchedule::Constant).unwrap();
    let ema2 = ema2_opt.expect("EMA missing");
    let _ = std::fs::remove_file(&ckpt);
    let _ = std::fs::remove_file(ckpt.with_extension("optim.safetensors"));

    assert_eq!(m2.config, model.config);
    assert_eq!(opt2.step, opt.step);
    assert_eq!(
        model.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
        m2.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
    );
    assert_eq!(
        ema.shadow.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
        ema2.shadow.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
    );

    let sc = FlowSampleConfig {
        steps: 4,
        cfg_scale: 2.5,
        solver: OdeSolver::Heun,
        ..Default::default()
    };
    let lat = sample_flow_latents(
        &ema2.shadow,
        &text_cond[..l_text * td],
        &pooled_cond[..td],
        l_text,
        None,
        &sc,
    )
    .unwrap();
    assert_eq!(lat.len(), cfg.latent_channels * cfg.latent_h * cfg.latent_w);
    assert!(lat.iter().all(|v| v.is_finite()));
}

#[test]
fn flow_exotic_symplectic_o1_tropical_wy_grad_checkpoint_and_sample() {
    use crate::flow::model::ExoticMlpType;

    let mut cfg = tiny_flow_config();
    cfg.mlp_type = ExoticMlpType::Symplectic { num_layers: 3, dt: 0.25 };
    let mut model = init_nonzero_for_grad_check(cfg.clone(), 9090);

    let batch = 2;
    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    let mut rng = rand::rngs::StdRng::seed_from_u64(321);
    let x_t: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let timesteps = vec![0.25_f32, 0.78_f32];
    let drop_mask = vec![false, true];

    // 1. Verify Compact WY preconditioning preserves exact velocity predictions.
    let v_before_wy = model
        .forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text)
        .unwrap();
    model.apply_wy_preconditioning(4);
    assert!(model.blocks[0].attn_wy.is_some());
    let v_after_wy = model
        .forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text)
        .unwrap();
    let wy_err = v_before_wy
        .iter()
        .zip(v_after_wy.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(wy_err < 1e-4, "Flow WY invariance drift: {wy_err}");

    // 2. Finite-difference gradient check through Symplectic O(1)-memory stack & WY-preconditioned QKV.
    let cache = flow_forward_train(
        &model, &x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text,
    )
    .unwrap();
    let mut grad = FlowGradients::zeros_for(&model);
    let _ = flow_backward(
        &model, &cache, &x_t, &text_cond, &pooled_cond, &drop_mask, None, &v_target, &mut grad,
    )
    .unwrap();

    let eval_loss = |m: &FlowImageTransformer| -> f64 {
        let v = m
            .forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text)
            .unwrap();
        v.iter()
            .zip(v_target.iter())
            .map(|(&p, &t)| ((p - t) as f64).powi(2))
            .sum::<f64>()
            / v.len() as f64
    };
    let eps = 1e-3_f32;
    macro_rules! check_fd {
        ($name:expr, $slice:expr, $analyt:expr) => {{
            let len = $slice.len();
            let step = (len / 4).max(1);
            let mut max_mag = 0.0_f64;
            for idx in (0..len).step_by(step).take(4) {
                let orig = $slice[idx];
                $slice[idx] = orig + eps;
                let lp = eval_loss(&model);
                $slice[idx] = orig - eps;
                let lm = eval_loss(&model);
                $slice[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = $analyt[idx] as f64;
                let abs_err = (num - ana).abs();
                let rel_err = abs_err / num.abs().max(ana.abs()).max(1e-4);
                max_mag = max_mag.max(ana.abs());
                assert!(
                    abs_err < 2e-3 || rel_err < 2e-2,
                    "Flow Symplectic/WY FD mismatch {}[{idx}]: ana={ana:.6}, num={num:.6}",
                    $name
                );
            }
            assert!(max_mag > 1e-6, "Flow {} got near-zero grad", $name);
        }};
    }
    check_fd!("blk0.adaln_bias", model.blocks[0].adaln_bias, grad.blocks[0].adaln_bias);
    check_fd!("blk0.qkv_proj", model.blocks[0].qkv_proj.weight, grad.blocks[0].qkv_proj.weight);
    for l in 0..3 {
        check_fd!(format!("blk0.symp.{l}.w_v"), model.blocks[0].symplectic.as_mut().unwrap().blocks[l].w_v, &grad.blocks[0].symplectic.as_ref().unwrap()[l].dw_v);
        check_fd!(format!("blk0.symp.{l}.b_v"), model.blocks[0].symplectic.as_mut().unwrap().blocks[l].b_v, &grad.blocks[0].symplectic.as_ref().unwrap()[l].db_v);
        check_fd!(format!("blk0.symp.{l}.w_t"), model.blocks[0].symplectic.as_mut().unwrap().blocks[l].w_t, &grad.blocks[0].symplectic.as_ref().unwrap()[l].dw_t);
        check_fd!(format!("blk0.symp.{l}.b_t"), model.blocks[0].symplectic.as_mut().unwrap().blocks[l].b_t, &grad.blocks[0].symplectic.as_ref().unwrap()[l].db_t);
    }

    // 3. Enable Tropical bidirectional pruning (seq=7 > top_k=5), train + EMA + checkpoint + ODE sample!
    model.config.tropical_attn_topk = 5;
    let mut ema = FlowEma::new(&model, 0.99);
    let mut opt = FlowAdamW::new(&model, FlowAdamWConfig { lr: 2e-3, ..Default::default() });
    let input = FlowBatchInput {
        x1_clean: &x_t,
        text_cond: &text_cond,
        pooled_cond: &pooled_cond,
        drop_mask: &drop_mask,
        ref_latents: None,
        batch,
        l_text,
    };
    for _ in 0..3 {
        flow_train_step(&mut model, &mut opt, Some(&mut ema), &mut grad, &input, &mut rng).unwrap();
    }

    let ckpt = std::env::temp_dir().join(format!(
        "klearu_flow_exotic_symp_{}.safetensors",
        std::process::id()
    ));
    save_flow_with_optimizer(&model, Some(&ema), &opt, &ckpt).unwrap();
    let (m2, ema2_opt, opt2) =
        load_flow_with_optimizer(&ckpt, FlowAdamWConfig::default(), LrSchedule::Constant).unwrap();
    let ema2 = ema2_opt.expect("EMA missing");
    let _ = std::fs::remove_file(&ckpt);
    let _ = std::fs::remove_file(ckpt.with_extension("optim.safetensors"));

    assert_eq!(m2.config, model.config);
    assert!(m2.blocks[0].attn_wy.is_some());
    assert_eq!(opt2.step, opt.step);
    assert_eq!(
        model.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
        m2.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
    );

    let sc = FlowSampleConfig {
        steps: 4,
        cfg_scale: 2.0,
        solver: OdeSolver::Euler,
        ..Default::default()
    };
    let lat = sample_flow_latents(
        &ema2.shadow,
        &text_cond[..l_text * td],
        &pooled_cond[..td],
        l_text,
        None,
        &sc,
    )
    .unwrap();
    assert_eq!(lat.len(), cfg.latent_channels * cfg.latent_h * cfg.latent_w);
    assert!(lat.iter().all(|v| v.is_finite()));
}

/// Exact f64 REPA cosine loss matching `repa_cosine_loss_and_grad` for crisp finite differences.
fn repa_loss_f64(
    hidden: &[f32],
    teacher: &[f32],
    n_tokens: usize,
    hidden_dim: usize,
    teacher_dim: usize,
) -> f64 {
    const NORM_EPS: f64 = 1e-12;
    let mut sum = 0.0_f64;
    for r in 0..n_tokens {
        let u = &hidden[r * hidden_dim..r * hidden_dim + teacher_dim];
        let z = &teacher[r * teacher_dim..(r + 1) * teacher_dim];
        let mut u_sq = 0.0_f64;
        let mut z_sq = 0.0_f64;
        let mut dot = 0.0_f64;
        for j in 0..teacher_dim {
            let uj = u[j] as f64;
            let zj = z[j] as f64;
            u_sq += uj * uj;
            z_sq += zj * zj;
            dot += uj * zj;
        }
        let cos = dot / ((u_sq + NORM_EPS).sqrt() * (z_sq + NORM_EPS).sqrt());
        sum += 1.0 - cos;
    }
    sum / (n_tokens as f64)
}

#[test]
fn finite_difference_gradients_sigreg_and_repa_aux() {
    let cfg = tiny_flow_config();
    let mut model = init_nonzero_for_grad_check(cfg.clone(), 2027);

    let batch = 2;
    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;
    let d = cfg.hidden_size;
    let teacher_dim = 10; // strictly < hidden_size (16) to test orthogonal slice projection
    let repa_layer = 0;   // strictly intermediate layer (0 of 2)

    let mut rng = rand::rngs::StdRng::seed_from_u64(424242);
    let x_t: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let ref_lat: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let repa_targets: Vec<f32> = (0..batch * n_img * teacher_dim)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    let timesteps = vec![0.29_f32, 0.71_f32];
    let drop_mask = vec![false, true];

    let aux_cfg = FlowAuxConfig {
        sigreg_weight: 2.0,
        repa_weight: 0.75,
        repa_layer: Some(repa_layer),
    };

    let cache = flow_forward_train(
        &model,
        &x_t,
        &timesteps,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        batch,
        l_text,
    )
    .unwrap();

    // Baseline MSE-only grad to verify SIGReg + REPA genuinely inject upstream gradients.
    let mut grad_mse = FlowGradients::zeros_for(&model);
    let mse_only = flow_backward(
        &model,
        &cache,
        &x_t,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        &v_target,
        &mut grad_mse,
    )
    .unwrap();

    let mut grad = FlowGradients::zeros_for(&model);
    let metrics = flow_backward_with_aux(
        &model,
        &cache,
        &x_t,
        &text_cond,
        &pooled_cond,
        &drop_mask,
        Some(&ref_lat),
        &v_target,
        &mut grad,
        &aux_cfg,
        Some(&repa_targets),
    )
    .unwrap();

    assert!((metrics.mse_loss - mse_only).abs() < 1e-6);
    assert!(metrics.sigreg_loss > 0.0 && metrics.sigreg_loss.is_finite());
    assert!(metrics.repa_loss > 0.0 && metrics.repa_loss.is_finite());
    let expected_total = metrics.mse_loss
        + aux_cfg.sigreg_weight * metrics.sigreg_loss
        + aux_cfg.repa_weight * metrics.repa_loss;
    assert!((metrics.total_loss - expected_total).abs() < 1e-6);

    // Downstream of x_final_img (patch_out, final_adaln) must be untouched by SIGReg/REPA.
    assert_eq!(grad.patch_out.weight, grad_mse.patch_out.weight);
    assert_eq!(grad.final_adaln.weight, grad_mse.final_adaln.weight);
    // Upstream blocks must have strictly different gradients.
    let diff_blk0: f32 = grad.blocks[0]
        .qkv_proj
        .weight
        .iter()
        .zip(grad_mse.blocks[0].qkv_proj.weight.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let diff_blk1: f32 = grad.blocks[1]
        .qkv_proj
        .weight
        .iter()
        .zip(grad_mse.blocks[1].qkv_proj.weight.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_blk0 > 1e-3, "REPA + SIGReg must affect blk.0 grads (diff={diff_blk0})");
    assert!(diff_blk1 > 5e-4, "SIGReg must affect blk.1 grads (diff={diff_blk1})");

    // Verify standalone repa_cosine_loss_and_grad matches direct formula.
    let (repa_chk, _) =
        repa_cosine_loss_and_grad(&cache.blocks[repa_layer].x_out_img, &repa_targets, batch * n_img, d, teacher_dim);
    assert!((repa_chk - metrics.repa_loss).abs() < 1e-6);

    let sigreg = SigRegEtfLoss::new(SigRegEtfConfig::new(d));
    let eval_total_loss = |m: &FlowImageTransformer| -> f64 {
        let c = flow_forward_train(
            m,
            &x_t,
            &timesteps,
            &text_cond,
            &pooled_cond,
            &drop_mask,
            Some(&ref_lat),
            batch,
            l_text,
        )
        .unwrap();
        let mse = c
            .v_pred
            .iter()
            .zip(v_target.iter())
            .map(|(&p, &t)| ((p - t) as f64).powi(2))
            .sum::<f64>()
            / c.v_pred.len() as f64;
        let sl = sigreg.loss_f64(&c.x_final_img, batch * n_img);
        let rl = repa_loss_f64(
            &c.blocks[repa_layer].x_out_img,
            &repa_targets,
            batch * n_img,
            d,
            teacher_dim,
        );
        mse + (aux_cfg.sigreg_weight as f64) * sl + (aux_cfg.repa_weight as f64) * rl
    };

    let eps = 5e-4_f32;
    let mut worst_abs_err = 0.0_f64;

    macro_rules! check_aux_fd {
        ($name:expr, $param:expr, $analyt:expr) => {{
            let len = $param.len();
            let step = (len / 5).max(1);
            let mut max_mag = 0.0_f64;
            for idx in (0..len).step_by(step).take(5) {
                let orig = $param[idx];
                $param[idx] = orig + eps;
                let lp = eval_total_loss(&model);
                $param[idx] = orig - eps;
                let lm = eval_total_loss(&model);
                $param[idx] = orig;

                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = $analyt[idx] as f64;
                let abs_err = (num - ana).abs();
                worst_abs_err = worst_abs_err.max(abs_err);
                max_mag = max_mag.max(ana.abs());
                assert!(
                    abs_err < 1e-3,
                    "aux grad mismatch in {}[{idx}]: analytical={ana:.6}, numerical={num:.6}, abs={abs_err:.6}",
                    $name
                );
            }
            assert!(
                max_mag > 1e-6,
                "parameter {} unexpectedly received near-zero gradient ({max_mag:.3e})",
                $name
            );
        }};
    }

    check_aux_fd!("patch_in.weight", model.patch_in.weight, grad.patch_in.weight);
    check_aux_fd!("ref_type_embed", model.ref_type_embed, grad.ref_type_embed);
    check_aux_fd!("text_in.weight", model.text_in.weight, grad.text_in.weight);
    check_aux_fd!("text_in_norm.gamma", model.text_in_norm.gamma, grad.text_in_norm_gamma);
    check_aux_fd!("null_text_embed", model.null_text_embed, grad.null_text_embed);
    check_aux_fd!("pooled_in.weight", model.pooled_in.weight, grad.pooled_in.weight);
    check_aux_fd!("null_pooled_embed", model.null_pooled_embed, grad.null_pooled_embed);
    check_aux_fd!("t_mlp1.weight", model.t_mlp1.weight, grad.t_mlp1.weight);
    check_aux_fd!("t_mlp2.weight", model.t_mlp2.weight, grad.t_mlp2.weight);
    check_aux_fd!("shared_adaln.weight", model.shared_adaln.weight, grad.shared_adaln.weight);
    for l in 0..cfg.num_layers {
        check_aux_fd!(format!("blk.{l}.adaln_bias"), model.blocks[l].adaln_bias, grad.blocks[l].adaln_bias);
        check_aux_fd!(format!("blk.{l}.qkv_proj.weight"), model.blocks[l].qkv_proj.weight, grad.blocks[l].qkv_proj.weight);
        check_aux_fd!(format!("blk.{l}.q_norm.gamma"), model.blocks[l].q_norm.gamma, grad.blocks[l].q_norm_gamma);
        check_aux_fd!(format!("blk.{l}.k_norm.gamma"), model.blocks[l].k_norm.gamma, grad.blocks[l].k_norm_gamma);
        check_aux_fd!(format!("blk.{l}.o_proj.weight"), model.blocks[l].o_proj.weight, grad.blocks[l].o_proj.weight);
        check_aux_fd!(format!("blk.{l}.mlp_gu.weight"), model.blocks[l].mlp_gu.weight, grad.blocks[l].mlp_gu.weight);
        check_aux_fd!(format!("blk.{l}.mlp_down.weight"), model.blocks[l].mlp_down.weight, grad.blocks[l].mlp_down.weight);
    }
    check_aux_fd!("final_adaln.weight", model.final_adaln.weight, grad.final_adaln.weight);
    check_aux_fd!("patch_out.weight", model.patch_out.weight, grad.patch_out.weight);

    eprintln!("[flow aux FD check] max abs error across all params (SIGReg + REPA@L0): {worst_abs_err:.3e}");

    // Also exercise `flow_train_step_with_aux` end-to-end with SIGReg + REPA + Sinkhorn OT.
    let mut opt = FlowAdamW::with_kind(&model, FlowAdamWConfig::default(), OptimizerKind::ZolotarevMuon);
    let mut ema = FlowEma::new(&model, 0.99);
    let input = FlowBatchInput {
        x1_clean: &x_t,
        text_cond: &text_cond,
        pooled_cond: &pooled_cond,
        drop_mask: &drop_mask,
        ref_latents: Some(&ref_lat),
        batch,
        l_text,
    };
    let (step_metrics, grad_norm) = flow_train_step_with_aux(
        &mut model,
        &mut opt,
        Some(&mut ema),
        &mut grad,
        &input,
        &aux_cfg,
        Some(&repa_targets),
        0.1,
        &mut rng,
    )
    .unwrap();
    assert!(step_metrics.total_loss.is_finite());
    assert!(step_metrics.sigreg_loss > 0.0);
    assert!(step_metrics.repa_loss > 0.0);
    assert!(grad_norm > 0.0 && grad_norm.is_finite());
    assert_eq!(opt.step, 1);
    assert_eq!(ema.updates, 1);
}

#[test]
fn zolotarev_muon_optimizer_and_sinkhorn_ot_coupling() {
    use crate::flow::model::ExoticMlpType;

    // 1. Verify Sinkhorn OT strictly reduces (or matches) squared transport distance while
    //    returning an exact bijection of the noise samples.
    let mut rng = rand::rngs::StdRng::seed_from_u64(1337);
    let batch = 8;
    let dim = 32;
    let x1: Vec<f32> = (0..batch * dim)
        .map(|i| {
            let b = i / dim;
            (if b % 2 == 0 { 1.5_f32 } else { -1.5_f32 }) + rng.gen_range(-0.1..0.1)
        })
        .collect();
    let x0 = sample_standard_normal(batch * dim, &mut rng);
    let x0_ot = pair_noise_sinkhorn_ot(&x1, &x0, batch, 0.1);

    let sq_dist = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&u, &v)| ((u - v) as f64).powi(2))
            .sum::<f64>()
            / (batch as f64)
    };
    let cost_indep = sq_dist(&x1, &x0);
    let cost_ot = sq_dist(&x1, &x0_ot);
    assert!(
        cost_ot < cost_indep,
        "Log-Sinkhorn OT should strictly reduce transport cost: indep={cost_indep:.3} vs ot={cost_ot:.3}"
    );
    // Exact permutation check: sum of squares and sum of elements are identical.
    let sum_orig: f64 = x0.iter().map(|&v| v as f64).sum();
    let sum_ot: f64 = x0_ot.iter().map(|&v| v as f64).sum();
    assert!((sum_orig - sum_ot).abs() < 1e-4, "OT pairing must be an exact bijection");

    // Disabled when eps == 0.0
    assert_eq!(pair_noise_sinkhorn_ot(&x1, &x0, batch, 0.0), x0);

    // 2. Verify FlowAdamW with Muon and ZolotarevMuon on both SwiGLU and Symplectic MLPs.
    for kind in [OptimizerKind::Muon, OptimizerKind::ZolotarevMuon] {
        for mlp_type in [
            ExoticMlpType::SwiGlu,
            ExoticMlpType::Symplectic { num_layers: 2, dt: 0.25 },
        ] {
            let mut cfg = tiny_flow_config();
            cfg.mlp_type = mlp_type;
            let mut model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
            model.init_weights(19);
            let mut opt = FlowAdamW::new(
                &model,
                FlowAdamWConfig {
                    lr: 1.5e-2,
                    weight_decay: 0.01,
                    clip_norm: 2.0,
                    ..Default::default()
                },
            );
            opt.set_kind(kind);
            assert_eq!(opt.kind, kind);
            let mut grad = FlowGradients::zeros_for(&model);
            let ds = FlowDataset::synthetic_classes(&cfg, 4, 3, false, 77);
            let (x1_b, txt_b, pool_b, _) = ds.gather_batch(&cfg, &[0, 1, 2, 3], &[false; 4]).unwrap();
            let input = FlowBatchInput {
                x1_clean: &x1_b,
                text_cond: &txt_b,
                pooled_cond: &pool_b,
                drop_mask: &[false; 4],
                ref_latents: None,
                batch: 4,
                l_text: ds.l_text,
            };

            let eval_mse = |m: &FlowImageTransformer| -> f32 {
                let mut erng = rand::rngs::StdRng::seed_from_u64(999);
                let noise = sample_standard_normal(x1_b.len(), &mut erng);
                let ts = [0.2, 0.4, 0.6, 0.8];
                let (xt, vt) = build_rectified_flow_targets(&x1_b, &noise, &ts, 4);
                let vp = m
                    .forward(&xt, &ts, &txt_b, &pool_b, &[false; 4], None, 4, ds.l_text)
                    .unwrap();
                vp.iter()
                    .zip(vt.iter())
                    .map(|(&p, &t)| (p - t).powi(2))
                    .sum::<f32>()
                    / vp.len() as f32
            };

            let init_mse = eval_mse(&model);
            let mut trng = rand::rngs::StdRng::seed_from_u64(555);
            for _ in 0..35 {
                flow_train_step(&mut model, &mut opt, None, &mut grad, &input, &mut trng).unwrap();
            }
            let final_mse = eval_mse(&model);
            eprintln!("[flow optim] {kind:?} ({mlp_type:?}): MSE {init_mse:.4} -> {final_mse:.4}");
            assert!(
                final_mse.is_finite() && final_mse < init_mse * 0.65,
                "{kind:?} ({mlp_type:?}) failed to converge: {init_mse:.4} -> {final_mse:.4}"
            );
        }
    }
}

#[test]
fn sota_ab_benchmark_adamw_vs_zolotarev_ot_sigreg() {
    // Compact pilot-architecture FlowImageTransformer on synthetic 4-class FlowDataset.
    let cfg = FlowConfig {
        latent_channels: 4,
        latent_h: 4,
        latent_w: 4,
        patch_size: 1, // 16 image tokens, patch_dim = 4
        text_dim: 16,
        max_text_tokens: 8,
        hidden_size: 32,
        num_layers: 4,
        num_heads: 4, // head_dim = 8
        mlp_intermediate: 64,
        time_embed_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        vae_scaling_factor: 1.0,
        ..FlowConfig::pilot()
    };

    let n_examples = 32;
    let l_text = 4;
    let batch_size = 8;
    let steps = 40_usize;
    let ds = FlowDataset::synthetic_classes(&cfg, n_examples, l_text, false, 2026);

    // Precompute clean per-class mean prototype latents [4, C*H*W] and conditioning prompts.
    let per_lat = cfg.latent_channels * cfg.latent_h * cfg.latent_w;
    let mut class_protos = vec![vec![0.0_f32; per_lat]; 4];
    let mut class_counts = [0_usize; 4];
    for i in 0..n_examples {
        let cls = i % 4;
        class_counts[cls] += 1;
        for k in 0..per_lat {
            class_protos[cls][k] += ds.latents[i * per_lat + k];
        }
    }
    for cls in 0..4 {
        for v in &mut class_protos[cls] {
            *v /= class_counts[cls] as f32;
        }
    }

    // Fixed validation batch for apples-to-apples Rectified-Flow MSE evaluation.
    let val_idxs: Vec<usize> = (0..8).collect();
    let (val_x1, val_txt, val_pool, _) = ds.gather_batch(&cfg, &val_idxs, &[false; 8]).unwrap();
    let mut val_rng = rand::rngs::StdRng::seed_from_u64(0xBEEF_1234);
    let val_noise = sample_standard_normal(val_x1.len(), &mut val_rng);
    let val_ts: Vec<f32> = (0..8).map(|i| 0.1 + 0.1 * (i as f32)).collect();
    let (val_xt, val_vt) = build_rectified_flow_targets(&val_x1, &val_noise, &val_ts, 8);

    let eval_val_mse = |m: &FlowImageTransformer| -> f32 {
        let vp = m
            .forward(&val_xt, &val_ts, &val_txt, &val_pool, &[false; 8], None, 8, l_text)
            .unwrap();
        vp.iter()
            .zip(val_vt.iter())
            .map(|(&p, &t)| (p - t).powi(2))
            .sum::<f32>()
            / vp.len() as f32
    };

    // 4-step Euler sampling quality across all 4 classes (3 seeds each = 12 samples):
    //   - mean L2 error to target class prototype
    //   - class-retrieval accuracy (nearest prototype matches conditioned class)
    //   - 4-step vs 24-step Euler trajectory straightness drift
    let eval_4step_euler = |m: &FlowImageTransformer| -> (f32, f32, f32) {
        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt()
        };
        let mut l2_sum = 0.0_f64;
        let mut drift_sum = 0.0_f64;
        let mut correct = 0_usize;
        let mut total = 0_usize;

        for cls in 0..4 {
            let txt = &ds.text_embeds[cls * l_text * cfg.text_dim..(cls + 1) * l_text * cfg.text_dim];
            let pool = &ds.pooled_embeds[cls * cfg.text_dim..(cls + 1) * cfg.text_dim];
            for seed in [11_u64, 22, 33] {
                let sc4 = FlowSampleConfig {
                    steps: 4,
                    cfg_scale: 2.0,
                    time_shift: 1.0,
                    solver: OdeSolver::Euler,
                    seed,
                    unconditional: false,
                };
                let sc16 = FlowSampleConfig {
                    steps: 16,
                    ..sc4.clone()
                };
                let gen4 = sample_flow_latents(m, txt, pool, l_text, None, &sc4).unwrap();
                let gen16 = sample_flow_latents(m, txt, pool, l_text, None, &sc16).unwrap();
                let d_target = l2(&gen4, &class_protos[cls]);
                let best_cls = (0..4)
                    .min_by(|&a, &b| {
                        l2(&gen4, &class_protos[a])
                            .total_cmp(&l2(&gen4, &class_protos[b]))
                    })
                    .unwrap();
                if best_cls == cls {
                    correct += 1;
                }
                l2_sum += d_target as f64;
                drift_sum += l2(&gen4, &gen16) as f64;
                total += 1;
            }
        }
        (
            (l2_sum / total as f64) as f32,
            (correct as f32) / (total as f32),
            (drift_sum / total as f64) as f32,
        )
    };

    // Identical initial weights & identical batch sequence for both A (baseline) and B (SOTA).
    let mut base_init = FlowImageTransformer::from_config(cfg.clone()).unwrap();
    base_init.init_weights(777);
    let init_mse = eval_val_mse(&base_init);

    let run_arm = |kind: OptimizerKind,
                   lr: f32,
                   sinkhorn_eps: f32,
                   sigreg_weight: f32|
     -> (f32, f32, f32, f32, f32, f32) {
        let mut model = base_init.clone();
        let mut ema = FlowEma::new(&model, 0.95);
        let mut opt = FlowAdamW::with_kind(
            &model,
            FlowAdamWConfig {
                lr,
                weight_decay: 0.01,
                clip_norm: 2.0,
                ..Default::default()
            },
            kind,
        );
        let mut grad = FlowGradients::zeros_for(&model);
        let aux_cfg = FlowAuxConfig {
            sigreg_weight,
            repa_weight: 0.0,
            repa_layer: None,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x507A_2026);
        let mut last_train_mse = 0.0_f32;
        let mut last_sigreg = 0.0_f32;

        for step in 0..steps {
            let start = (step * batch_size) % n_examples;
            let idxs: Vec<usize> = (0..batch_size).map(|k| (start + k) % n_examples).collect();
            let drop_mask: Vec<bool> = (0..batch_size).map(|k| (step + k) % 10 == 0).collect();
            let (x1, txt, pool, _) = ds.gather_batch(&cfg, &idxs, &[false; 8]).unwrap();
            let input = FlowBatchInput {
                x1_clean: &x1,
                text_cond: &txt,
                pooled_cond: &pool,
                drop_mask: &drop_mask,
                ref_latents: None,
                batch: batch_size,
                l_text,
            };
            let (metrics, _) = flow_train_step_with_aux(
                &mut model,
                &mut opt,
                Some(&mut ema),
                &mut grad,
                &input,
                &aux_cfg,
                None,
                sinkhorn_eps,
                &mut rng,
            )
            .unwrap();
            last_train_mse = metrics.mse_loss;
            last_sigreg = metrics.sigreg_loss;
        }
        let val_mse = eval_val_mse(&model);
        let (euler4_l2, euler4_acc, euler4_drift) = eval_4step_euler(&model);
        (val_mse, last_train_mse, last_sigreg, euler4_l2, euler4_acc, euler4_drift)
    };

    // Arm A: Baseline (AdamW, independent noise pairing, no SIGReg)
    let (base_val_mse, base_tr_mse, _, base_e4_l2, base_e4_acc, base_e4_drift) =
        run_arm(OptimizerKind::AdamW, 3e-3, 0.0, 0.0);

    // Arm B: SOTA combo (ZolotarevMuon + Log-Sinkhorn OT eps=0.1 + SIGReg-ETF w=0.05)
    let (sota_val_mse, sota_tr_mse, sota_sigreg, sota_e4_l2, sota_e4_acc, sota_e4_drift) =
        run_arm(OptimizerKind::ZolotarevMuon, 1.5e-2, 0.1, 0.05);

    eprintln!(
        "[Flow A/B 40-step benchmark] init_val_mse={init_mse:.4}\n  \
         Baseline (AdamW, indep noise)               : val_mse={base_val_mse:.4} | train_mse={base_tr_mse:.4} | 4-step Euler L2={base_e4_l2:.3} | cls_acc={:.0}% | 4v16_drift={base_e4_drift:.3}\n  \
         SOTA (ZolotarevMuon + OT(0.1) + SIGReg(0.05)): val_mse={sota_val_mse:.4} | train_mse={sota_tr_mse:.4} | sigreg={sota_sigreg:.4} | 4-step Euler L2={sota_e4_l2:.3} | cls_acc={:.0}% | 4v16_drift={sota_e4_drift:.3}",
        base_e4_acc * 100.0,
        sota_e4_acc * 100.0,
    );

    assert!(
        base_val_mse < init_mse * 0.6,
        "Baseline should converge: init={init_mse:.4} -> {base_val_mse:.4}"
    );
    assert!(
        sota_val_mse < init_mse * 0.5,
        "SOTA combo should converge strongly: init={init_mse:.4} -> {sota_val_mse:.4}"
    );
    assert!(
        sota_val_mse < base_val_mse,
        "SOTA combo should beat baseline val MSE: sota={sota_val_mse:.4} vs base={base_val_mse:.4}"
    );
    assert!(
        sota_e4_l2 < base_e4_l2,
        "SOTA combo should produce better 4-step Euler samples: sota_l2={sota_e4_l2:.3} vs base_l2={base_e4_l2:.3}"
    );
}

#[test]
fn flow_exotic_port_hamiltonian_grad_checkpoint_and_sample() {
    use crate::flow::meanflow::{
        meanflow_train_step_with_options, sample_meanflow_latents_with_adapter, MeanFlowAnchor,
        MeanFlowConfig, SpanModulationAdapter,
    };
    use crate::flow::model::ExoticMlpType;

    let mut cfg = tiny_flow_config();
    cfg.mlp_type = ExoticMlpType::PortHamiltonian {
        num_layers: 2,
        skew_rank: 4,
        diss_rank: 4,
        dt: 0.25,
    };
    let mut model = init_nonzero_for_grad_check(cfg.clone(), 9191);
    assert!(model.blocks[0].ph_mlp.is_some());
    assert!(model.param_count() > 0);

    let batch = 2;
    let l_text = 3;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;

    let mut rng = rand::rngs::StdRng::seed_from_u64(456);
    let x_t: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let v_target: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let timesteps = vec![0.23_f32, 0.77_f32];
    let drop_mask = vec![false, true];

    // 1. Exact finite-difference gradient check across all PortHamiltonianStack parameters.
    let cache = flow_forward_train(
        &model, &x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text,
    )
    .unwrap();
    let mut grad = FlowGradients::zeros_for(&model);
    let _ = flow_backward(
        &model, &cache, &x_t, &text_cond, &pooled_cond, &drop_mask, None, &v_target, &mut grad,
    )
    .unwrap();

    let eval_loss = |m: &FlowImageTransformer| -> f64 {
        let v = m
            .forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text)
            .unwrap();
        v.iter()
            .zip(v_target.iter())
            .map(|(&p, &t)| ((p - t) as f64).powi(2))
            .sum::<f64>()
            / v.len() as f64
    };
    let eps = 1e-3_f32;
    macro_rules! check_fd {
        ($name:expr, $slice:expr, $analyt:expr) => {{
            let len = $slice.len();
            let step = (len / 4).max(1);
            let mut max_mag = 0.0_f64;
            for idx in (0..len).step_by(step).take(4) {
                let orig = $slice[idx];
                $slice[idx] = orig + eps;
                let lp = eval_loss(&model);
                $slice[idx] = orig - eps;
                let lm = eval_loss(&model);
                $slice[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = $analyt[idx] as f64;
                let abs_err = (num - ana).abs();
                let rel_err = abs_err / num.abs().max(ana.abs()).max(1e-4);
                max_mag = max_mag.max(ana.abs());
                assert!(
                    abs_err < 2e-3 || rel_err < 2e-2,
                    "Flow PortHamiltonian FD mismatch {}[{idx}]: ana={ana:.6}, num={num:.6}",
                    $name
                );
            }
            assert!(max_mag > 1e-6, "Flow {} got near-zero grad", $name);
        }};
    }
    check_fd!("blk0.adaln_bias", model.blocks[0].adaln_bias, grad.blocks[0].adaln_bias);
    check_fd!("blk0.qkv_proj", model.blocks[0].qkv_proj.weight, grad.blocks[0].qkv_proj.weight);
    for k in 0..2 {
        check_fd!(
            format!("blk0.ph.{k}.u_j"),
            model.blocks[0].ph_mlp.as_mut().unwrap().blocks[k].u_j,
            &grad.blocks[0].ph_mlp.as_ref().unwrap()[k].d_u_j
        );
        check_fd!(
            format!("blk0.ph.{k}.v_j"),
            model.blocks[0].ph_mlp.as_mut().unwrap().blocks[k].v_j,
            &grad.blocks[0].ph_mlp.as_ref().unwrap()[k].d_v_j
        );
        check_fd!(
            format!("blk0.ph.{k}.l_r"),
            model.blocks[0].ph_mlp.as_mut().unwrap().blocks[k].l_r,
            &grad.blocks[0].ph_mlp.as_ref().unwrap()[k].d_l_r
        );
        check_fd!(
            format!("blk0.ph.{k}.h_raw"),
            model.blocks[0].ph_mlp.as_mut().unwrap().blocks[k].h_raw,
            &grad.blocks[0].ph_mlp.as_ref().unwrap()[k].d_h_raw
        );
        check_fd!(
            format!("blk0.ph.{k}.alpha"),
            model.blocks[0].ph_mlp.as_mut().unwrap().blocks[k].alpha,
            &grad.blocks[0].ph_mlp.as_ref().unwrap()[k].d_alpha
        );
    }

    // 2. Train with FlowAdamW (AdamW & ZolotarevMuon), FlowEma, and checkpoint bit-exact roundtrip.
    let mut ema = FlowEma::new(&model, 0.99);
    let mut opt = FlowAdamW::with_kind(
        &model,
        FlowAdamWConfig { lr: 2e-3, ..Default::default() },
        OptimizerKind::ZolotarevMuon,
    );
    let input = FlowBatchInput {
        x1_clean: &x_t,
        text_cond: &text_cond,
        pooled_cond: &pooled_cond,
        drop_mask: &drop_mask,
        ref_latents: None,
        batch,
        l_text,
    };
    for _ in 0..2 {
        flow_train_step(&mut model, &mut opt, Some(&mut ema), &mut grad, &input, &mut rng).unwrap();
    }
    opt.set_kind(OptimizerKind::AdamW);
    let mut span_adapter = SpanModulationAdapter::new(pd, 4, 16, 0xCAFE);
    let mf_cfg = MeanFlowConfig::default();
    let (mf_metrics, mf_gn) = meanflow_train_step_with_options(
        &mut model,
        &mut opt,
        Some(&mut ema),
        &mut grad,
        &input,
        &mf_cfg,
        Some(&mut span_adapter),
        3e-3,
        0.1,
        &mut rng,
    )
    .unwrap();
    assert!(mf_metrics.loss.is_finite() && mf_gn.is_finite() && mf_gn > 0.0);

    let ckpt = std::env::temp_dir().join(format!(
        "klearu_flow_exotic_ph_{}.safetensors",
        std::process::id()
    ));
    save_flow_with_optimizer(&model, Some(&ema), &opt, &ckpt).unwrap();
    let (m2, ema2_opt, opt2) =
        load_flow_with_optimizer(&ckpt, FlowAdamWConfig::default(), LrSchedule::Constant).unwrap();
    let ema2 = ema2_opt.expect("EMA missing");
    let _ = std::fs::remove_file(&ckpt);
    let _ = std::fs::remove_file(ckpt.with_extension("optim.safetensors"));

    assert_eq!(m2.config, model.config);
    assert_eq!(opt2.step, opt.step);
    assert_eq!(
        model.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
        m2.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
    );
    assert_eq!(
        ema.shadow.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
        ema2.shadow.forward(&x_t, &timesteps, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text).unwrap(),
    );

    // 3. Verify BOTH ODE sampling and 1-step / 2-step MeanFlow sampling on the loaded PH model.
    let sc_ode = FlowSampleConfig {
        steps: 4,
        cfg_scale: 2.0,
        solver: OdeSolver::Euler,
        ..Default::default()
    };
    let lat_ode = sample_flow_latents(
        &ema2.shadow,
        &text_cond[..l_text * td],
        &pooled_cond[..td],
        l_text,
        None,
        &sc_ode,
    )
    .unwrap();
    assert_eq!(lat_ode.len(), cfg.latent_channels * cfg.latent_h * cfg.latent_w);
    assert!(lat_ode.iter().all(|v| v.is_finite()));

    for &steps in &[1_usize, 2_usize] {
        let sc_mf = FlowSampleConfig {
            steps,
            cfg_scale: 2.0,
            solver: OdeSolver::Euler,
            ..Default::default()
        };
        let lat_mf = sample_meanflow_latents_with_adapter(
            &ema2.shadow,
            &text_cond[..l_text * td],
            &pooled_cond[..td],
            l_text,
            None,
            &sc_mf,
            Some(&span_adapter),
            MeanFlowAnchor::ForwardStart,
        )
        .unwrap();
        assert_eq!(lat_mf.len(), cfg.latent_channels * cfg.latent_h * cfg.latent_w);
        assert!(lat_mf.iter().all(|v| v.is_finite()));
    }
}
