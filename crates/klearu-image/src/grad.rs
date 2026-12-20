//! Gradient buffers for [`ImageTransformer`]. Shape-identical to the
//! model's param tensors so we can update params in place via the
//! optimizer.
//!
//! [`ImageTransformer`]: crate::model::ImageTransformer

use crate::exotic_arch::SymplecticBlockGrads;
use crate::model::{ImageBlock, ImageTransformer, ImageTransformerConfig};
use klearu_accel::etf::ZeroWeightEtfMlpGrads;

/// Per-block gradient buffer. Field-for-field mirror of `ImageBlock`.
#[derive(Clone)]
pub struct BlockGrad {
    pub norm_attn_gamma: Vec<f32>,
    pub q_proj_w: Vec<f32>,
    pub k_proj_w: Vec<f32>,
    pub v_proj_w: Vec<f32>,
    pub o_proj_w: Vec<f32>,
    pub o_proj_ldr_dg: Option<Vec<f32>>,
    pub o_proj_ldr_dh: Option<Vec<f32>>,
    pub cayley_du: Option<Vec<f32>>,
    pub cayley_dv: Option<Vec<f32>>,
    pub norm_mlp_gamma: Vec<f32>,
    pub mlp_gate_w: Vec<f32>,
    pub mlp_up_w: Vec<f32>,
    pub mlp_down_w: Vec<f32>,
    pub etf_mlp: Option<ZeroWeightEtfMlpGrads>,
    pub symplectic: Option<Vec<SymplecticBlockGrads>>,
}

impl BlockGrad {
    pub fn zeros_for(block: &ImageBlock) -> Self {
        Self {
            norm_attn_gamma: vec![0.0; block.norm_attn.gamma.len()],
            q_proj_w:        vec![0.0; block.q_proj.weight.len()],
            k_proj_w:        vec![0.0; block.k_proj.weight.len()],
            v_proj_w:        vec![0.0; block.v_proj.weight.len()],
            o_proj_w:        vec![0.0; block.o_proj.weight.len()],
            o_proj_ldr_dg:   block.o_proj_ldr.as_ref().map(|ldr| vec![0.0; ldr.g().len()]),
            o_proj_ldr_dh:   block.o_proj_ldr.as_ref().map(|ldr| vec![0.0; ldr.h().len()]),
            cayley_du:       block.cayley_rotor.as_ref().map(|r| vec![0.0; r.u.len()]),
            cayley_dv:       block.cayley_rotor.as_ref().map(|r| vec![0.0; r.v.len()]),
            norm_mlp_gamma:  vec![0.0; block.norm_mlp.gamma.len()],
            mlp_gate_w:      vec![0.0; block.mlp_gate.weight.len()],
            mlp_up_w:        vec![0.0; block.mlp_up.weight.len()],
            mlp_down_w:      vec![0.0; block.mlp_down.weight.len()],
            etf_mlp:         block.etf_mlp.as_ref().map(|e| ZeroWeightEtfMlpGrads::new(e.num_atoms())),
            symplectic:      block.symplectic.as_ref().map(|s| {
                s.blocks.iter().map(SymplecticBlockGrads::zeros_for).collect()
            }),
        }
    }

    pub fn zero_inplace(&mut self) {
        self.norm_attn_gamma.fill(0.0);
        self.q_proj_w.fill(0.0);
        self.k_proj_w.fill(0.0);
        self.v_proj_w.fill(0.0);
        self.o_proj_w.fill(0.0);
        if let Some(ref mut dg) = self.o_proj_ldr_dg { dg.fill(0.0); }
        if let Some(ref mut dh) = self.o_proj_ldr_dh { dh.fill(0.0); }
        if let Some(ref mut du) = self.cayley_du { du.fill(0.0); }
        if let Some(ref mut dv) = self.cayley_dv { dv.fill(0.0); }
        self.norm_mlp_gamma.fill(0.0);
        self.mlp_gate_w.fill(0.0);
        self.mlp_up_w.fill(0.0);
        self.mlp_down_w.fill(0.0);
        if let Some(ref mut etf) = self.etf_mlp { etf.zero(); }
        if let Some(ref mut symp) = self.symplectic {
            for sb in symp.iter_mut() {
                sb.dw_v.fill(0.0);
                sb.db_v.fill(0.0);
                sb.dw_t.fill(0.0);
                sb.db_t.fill(0.0);
            }
        }
    }
}

/// Full model gradient buffer. One per training step (or accumulated
/// across micro-batches).
#[derive(Clone)]
pub struct Gradients {
    pub embed: Vec<f32>,           // [unified_vocab, hidden]
    pub pos_embed: Vec<f32>,       // [max_seq_len, hidden]
    pub blocks: Vec<BlockGrad>,    // length == num_layers
    pub final_norm_gamma: Vec<f32>, // [hidden]
    pub lm_head_w: Vec<f32>,       // [vocab_image, hidden]
}

impl Gradients {
    pub fn for_each_buffer(&self, mut f: impl FnMut(&[f32])) {
        f(&self.embed);
        f(&self.pos_embed);
        for b in &self.blocks {
            f(&b.norm_attn_gamma);
            f(&b.q_proj_w);
            f(&b.k_proj_w);
            f(&b.v_proj_w);
            f(&b.o_proj_w);
            if let Some(ref dg) = b.o_proj_ldr_dg { f(dg); }
            if let Some(ref dh) = b.o_proj_ldr_dh { f(dh); }
            if let Some(ref du) = b.cayley_du { f(du); }
            if let Some(ref dv) = b.cayley_dv { f(dv); }
            f(&b.norm_mlp_gamma);
            f(&b.mlp_gate_w);
            f(&b.mlp_up_w);
            f(&b.mlp_down_w);
            if let Some(ref etf) = b.etf_mlp {
                f(&etf.d_gate_scale);
                f(&etf.d_gate_bias);
                f(&etf.d_out_scale);
            }
            if let Some(ref symp) = b.symplectic {
                for sb in symp {
                    f(&sb.dw_v);
                    f(&sb.db_v);
                    f(&sb.dw_t);
                    f(&sb.db_t);
                }
            }
        }
        f(&self.final_norm_gamma);
        f(&self.lm_head_w);
    }

    pub fn for_each_buffer_mut(&mut self, mut f: impl FnMut(&mut [f32])) {
        f(&mut self.embed);
        f(&mut self.pos_embed);
        for b in &mut self.blocks {
            f(&mut b.norm_attn_gamma);
            f(&mut b.q_proj_w);
            f(&mut b.k_proj_w);
            f(&mut b.v_proj_w);
            f(&mut b.o_proj_w);
            if let Some(ref mut dg) = b.o_proj_ldr_dg { f(dg); }
            if let Some(ref mut dh) = b.o_proj_ldr_dh { f(dh); }
            if let Some(ref mut du) = b.cayley_du { f(du); }
            if let Some(ref mut dv) = b.cayley_dv { f(dv); }
            f(&mut b.norm_mlp_gamma);
            f(&mut b.mlp_gate_w);
            f(&mut b.mlp_up_w);
            f(&mut b.mlp_down_w);
            if let Some(ref mut etf) = b.etf_mlp {
                f(&mut etf.d_gate_scale);
                f(&mut etf.d_gate_bias);
                f(&mut etf.d_out_scale);
            }
            if let Some(ref mut symp) = b.symplectic {
                for sb in symp.iter_mut() {
                    f(&mut sb.dw_v);
                    f(&mut sb.db_v);
                    f(&mut sb.dw_t);
                    f(&mut sb.db_t);
                }
            }
        }
        f(&mut self.final_norm_gamma);
        f(&mut self.lm_head_w);
    }

    /// Average accumulated examples, then clip their global gradient norm.
    /// Returns the norm before clipping. Refuse non-finite gradients.
    pub fn average_and_clip(&mut self, examples: usize, max_norm: f32) -> crate::Result<f32> {
        use rayon::prelude::*;
        if examples == 0 || !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(crate::ImageGenError::Config("invalid gradient averaging/clipping configuration".into()));
        }
        let scale = 1.0 / examples as f32;
        let mut sum = 0.0_f64;
        self.for_each_buffer_mut(|buf| {
            if buf.len() >= 16_384 {
                sum += buf
                    .par_chunks_mut(8192)
                    .map(|chunk| {
                        let mut local = 0.0_f64;
                        for x in chunk {
                            *x *= scale;
                            local += (*x as f64) * (*x as f64);
                        }
                        local
                    })
                    .sum::<f64>();
            } else {
                for x in buf {
                    *x *= scale;
                    sum += (*x as f64) * (*x as f64);
                }
            }
        });
        let norm = sum.sqrt() as f32;
        if !norm.is_finite() { return Err(crate::ImageGenError::Config("non-finite gradient norm".into())); }
        if norm > max_norm {
            let clip = max_norm / norm;
            self.for_each_buffer_mut(|buf| {
                if buf.len() >= 16_384 {
                    buf.par_iter_mut().for_each(|x| *x *= clip);
                } else {
                    for x in buf { *x *= clip; }
                }
            });
        }
        Ok(norm)
    }
    pub fn zeros_for(model: &ImageTransformer) -> Self {
        Self {
            embed:            vec![0.0; model.embed.len()],
            pos_embed:        vec![0.0; model.pos_embed.len()],
            blocks:           model.blocks.iter().map(BlockGrad::zeros_for).collect(),
            final_norm_gamma: vec![0.0; model.final_norm.gamma.len()],
            lm_head_w:        vec![0.0; model.lm_head.weight.len()],
        }
    }

    pub fn zero_inplace(&mut self) {
        for v in self.embed.iter_mut() { *v = 0.0; }
        for v in self.pos_embed.iter_mut() { *v = 0.0; }
        for b in self.blocks.iter_mut() { b.zero_inplace(); }
        for v in self.final_norm_gamma.iter_mut() { *v = 0.0; }
        for v in self.lm_head_w.iter_mut() { *v = 0.0; }
    }

    pub fn from_config(cfg: &ImageTransformerConfig) -> Self {
        let d = cfg.hidden_size;
        let tmpl = ImageBlock::new(cfg);
        Self {
            embed: vec![0.0; cfg.unified_vocab_size() * d],
            pos_embed: vec![0.0; cfg.max_seq_len() * d],
            blocks: (0..cfg.num_layers).map(|_| BlockGrad::zeros_for(&tmpl)).collect(),
            final_norm_gamma: vec![0.0; d],
            lm_head_w: vec![0.0; cfg.vocab_image * d],
        }
    }
}
