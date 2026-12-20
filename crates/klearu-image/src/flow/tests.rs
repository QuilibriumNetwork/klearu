//! Comprehensive CPU-only unit tests for the Rectified-Flow continuous-latent
//! image transformer (`flow` module).

use rand::{Rng, SeedableRng};

use crate::flow::backward::{
    build_rectified_flow_targets, flow_backward, flow_forward_train, flow_train_step,
    sample_standard_normal, FlowBatchInput,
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
use crate::optim::LrSchedule;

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
