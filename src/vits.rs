// Rust guideline compliant 2026-02-21

//! Pure-Rust flat VITS inference engine compatible with `piper1-gpl` voices.
//!
//! Runs all four Piper VITS stages (text encoder, stochastic duration
//! predictor, residual coupling flow, and HiFi-GAN vocoder) directly on
//! channel-major `Vec<f32>` buffers with zero tensor framework dependencies.

use std::collections::HashMap;

use crate::error::Error;
use crate::format::{ConvGeom, TensorData, VoiceAsset, VoiceHeader};
use crate::g2p::PhonemeIdMap;
use crate::kernels::{
    conv_transpose1d, conv1d_depthwise, conv1d_direct_into, conv1d_im2col_gemm, conv1d_k1,
    gelu_erf, layer_norm, leaky_relu_inplace, leaky_relu_into,
};

/// Number of bins in the duration predictor's rational-quadratic spline flow.
const SPLINE_BINS: usize = 10;

/// Linear-tail boundary for the rational-quadratic spline transform.
const SPLINE_TAIL: f64 = 5.0;

/// Minimum normalized bin width/height in the spline transform.
const MIN_BIN: f64 = 1e-3;

/// Minimum interior derivative in the spline transform.
const MIN_DERIV: f64 = 1e-3;

/// Channel-wise `LayerNorm` epsilon used across VITS encoder and duration stacks.
const LAYER_NORM_EPS: f64 = 1e-5;

/// HiFi-GAN internal leaky-ReLU slope.
const HIFI_LEAKY_SLOPE: f32 = 0.1;

/// HiFi-GAN final pre-projection leaky-ReLU slope (`PyTorch` default).
const HIFI_FINAL_LEAKY_SLOPE: f32 = 0.01;

/// Internal per-call synthesis parameters resolved from defaults and user options.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VitsParams {
    pub(crate) noise_scale: f64,
    pub(crate) length_scale: f64,
    pub(crate) noise_w: f64,
    pub(crate) seed: u64,
}

#[derive(Debug)]
struct ConvWeight {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    c_in: usize,
    c_out: usize,
    k: usize,
    geom: ConvGeom,
}

impl ConvWeight {
    fn from_maps(
        tensors: &HashMap<String, TensorData>,
        geoms: &HashMap<String, ConvGeom>,
        name: &str,
        transpose: bool,
    ) -> Result<Self, Error> {
        let wt = tensors
            .get(&format!("{name}.weight"))
            .ok_or_else(|| Error::invalid_asset(format!("missing weight `{name}.weight`")))?;
        if wt.dims.len() != 3 {
            return Err(Error::invalid_asset(format!(
                "expected 3D conv weight for `{name}`, got {:?}",
                wt.dims
            )));
        }
        let b = tensors.get(&format!("{name}.bias")).map(|t| t.data.clone());
        let mut geom = geoms.get(name).copied().unwrap_or(ConvGeom {
            stride: 1,
            pad: 0,
            dilation: 1,
        });
        geom.stride = geom.stride.max(1);
        geom.dilation = geom.dilation.max(1);
        let (c_in, c_out, k) = if transpose {
            (wt.dims[0], wt.dims[1], wt.dims[2])
        } else {
            (wt.dims[1], wt.dims[0], wt.dims[2])
        };
        Ok(Self {
            w: wt.data.clone(),
            b,
            c_in,
            c_out,
            k,
            geom,
        })
    }

    fn run_dense(&self, x: &[f32], len: usize) -> Vec<f32> {
        if self.k == 1 && self.geom.pad == 0 && self.geom.dilation == 1 {
            conv1d_k1(x, self.c_in, len, &self.w, self.b.as_deref(), self.c_out)
        } else if self.geom.dilation == 1 {
            conv1d_im2col_gemm(
                x,
                self.c_in,
                len,
                &self.w,
                self.b.as_deref(),
                self.c_out,
                self.k,
                self.geom.pad,
            )
        } else {
            let l_out = len + 2 * self.geom.pad - self.geom.dilation * (self.k - 1);
            let mut out = vec![0.0f32; self.c_out * l_out];
            conv1d_direct_into(
                x,
                self.c_in,
                len,
                &self.w,
                self.b.as_deref(),
                self.c_out,
                self.k,
                self.geom.pad,
                self.geom.dilation,
                &mut out,
            );
            out
        }
    }

    fn run_direct(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
        let l_out = len + 2 * self.geom.pad - self.geom.dilation * (self.k - 1);
        let mut out = vec![0.0f32; self.c_out * l_out];
        self.run_direct_into(x, len, &mut out);
        (out, l_out)
    }

    fn run_direct_into(&self, x: &[f32], len: usize, out: &mut [f32]) {
        conv1d_direct_into(
            x,
            self.c_in,
            len,
            &self.w,
            self.b.as_deref(),
            self.c_out,
            self.k,
            self.geom.pad,
            self.geom.dilation,
            out,
        );
    }

    fn run_transpose(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
        conv_transpose1d(
            x,
            self.c_in,
            len,
            &self.w,
            self.b.as_deref(),
            self.c_out,
            self.k,
            self.geom.pad,
            self.geom.stride,
        )
    }

    fn run_depthwise(&self, x: &[f32], len: usize) -> Vec<f32> {
        conv1d_depthwise(
            x,
            self.c_out,
            len,
            &self.w,
            self.b.as_deref(),
            self.k,
            self.geom.pad,
            self.geom.dilation,
        )
        .0
    }
}

#[derive(Debug)]
struct LayerNormWeight {
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl LayerNormWeight {
    fn from_map(tensors: &HashMap<String, TensorData>, base: &str) -> Result<Self, Error> {
        let gamma = tensors
            .get(&format!("{base}.gamma"))
            .ok_or_else(|| Error::invalid_asset(format!("missing `{base}.gamma`")))?
            .data
            .clone();
        let beta = tensors
            .get(&format!("{base}.beta"))
            .ok_or_else(|| Error::invalid_asset(format!("missing `{base}.beta`")))?
            .data
            .clone();
        Ok(Self { gamma, beta })
    }

    fn run(&self, x: &[f32], c: usize, t: usize) -> Vec<f32> {
        layer_norm(x, c, t, &self.gamma, &self.beta, LAYER_NORM_EPS)
    }
}

#[derive(Debug)]
struct EncLayer {
    fused_qkv_w: Vec<f32>,
    fused_qkv_b: Vec<f32>,
    rel_k: Vec<f32>,
    rel_v: Vec<f32>,
    conv_o: ConvWeight,
    norm1: LayerNormWeight,
    ffn1: ConvWeight,
    ffn2: ConvWeight,
    norm2: LayerNormWeight,
}

#[derive(Debug)]
struct DdsLayer {
    sep: ConvWeight,
    norm1: LayerNormWeight,
    one_by_one: ConvWeight,
    norm2: LayerNormWeight,
}

#[derive(Debug)]
struct DdsStack {
    layers: [DdsLayer; 3],
}

impl DdsStack {
    fn from_maps(
        tensors: &HashMap<String, TensorData>,
        geoms: &HashMap<String, ConvGeom>,
        base: &str,
    ) -> Result<Self, Error> {
        let mut layers = Vec::with_capacity(3);
        for i in 0..3 {
            layers.push(DdsLayer {
                sep: ConvWeight::from_maps(
                    tensors,
                    geoms,
                    &format!("{base}.convs_sep.{i}"),
                    false,
                )?,
                norm1: LayerNormWeight::from_map(tensors, &format!("{base}.norms_1.{i}"))?,
                one_by_one: ConvWeight::from_maps(
                    tensors,
                    geoms,
                    &format!("{base}.convs_1x1.{i}"),
                    false,
                )?,
                norm2: LayerNormWeight::from_map(tensors, &format!("{base}.norms_2.{i}"))?,
            });
        }
        let layers: [DdsLayer; 3] = layers
            .try_into()
            .map_err(|_vec| Error::invalid_asset("expected 3 DDSConv layers"))?;
        Ok(Self { layers })
    }

    fn run(&self, input: &[f32], cond: Option<&[f32]>, channels: usize, frames: usize) -> Vec<f32> {
        let mut cur = match cond {
            Some(gv) => input.iter().zip(gv).map(|(&a, &b)| a + b).collect(),
            None => input.to_vec(),
        };
        for layer in &self.layers {
            let sep_out = layer.sep.run_depthwise(&cur, frames);
            let norm1_out = layer.norm1.run(&sep_out, channels, frames);
            let act1 = gelu_erf(&norm1_out);
            let proj_out = layer.one_by_one.run_dense(&act1, frames);
            let norm2_out = layer.norm2.run(&proj_out, channels, frames);
            let act2 = gelu_erf(&norm2_out);
            for (dst, &val) in cur.iter_mut().zip(&act2) {
                *dst += val;
            }
        }
        cur
    }
}

#[derive(Debug)]
struct ConvFlow {
    pre: ConvWeight,
    convs: DdsStack,
    proj: ConvWeight,
}

#[derive(Debug)]
struct CouplingFlow {
    pre: ConvWeight,
    in_layers: [ConvWeight; 4],
    rs_layers: [ConvWeight; 4],
    post: ConvWeight,
}

#[derive(Debug)]
enum ResBlock {
    /// Piper `x_low` / `low` / `medium`: 2 convs per block.
    Type2([ConvWeight; 2]),
    /// Piper `high`: 3 pairs of `(convs1, convs2)` per block.
    Type1(Box<[(ConvWeight, ConvWeight); 3]>),
}

struct EncoderOutput {
    m_p: Vec<f32>,
    logs_p: Vec<f32>,
    hidden: Vec<f32>,
}

/// Loaded single-voice VITS neural synthesizer.
#[derive(Debug)]
pub(crate) struct Vits {
    header: VoiceHeader,
    pub(crate) id_map: PhonemeIdMap,
    pub(crate) defaults: VitsParams,

    // Text encoder
    emb: Vec<f32>,
    n_vocab: usize,
    enc_layers: Vec<EncLayer>,
    enc_proj: ConvWeight,

    // Stochastic duration predictor
    dp_pre: ConvWeight,
    dp_convs: DdsStack,
    dp_proj: ConvWeight,
    dp_flows: [ConvFlow; 3], // reversed order: [7, 5, 3]
    dp_affine_m: [f32; 2],
    dp_affine_exp_neg_logs: [f32; 2],

    // Residual coupling flow (reversed order: [6, 4, 2, 0])
    flow_couplings: [CouplingFlow; 4],

    // HiFi-GAN decoder
    dec_conv_pre: ConvWeight,
    dec_ups: Vec<ConvWeight>,
    dec_resblocks: Vec<ResBlock>,
    dec_conv_post: ConvWeight,
}

impl Vits {
    /// Initializes VITS weights and geometry from an unpacked `VoiceAsset`.
    #[expect(
        clippy::too_many_lines,
        reason = "structured single-pass initialization across all four VITS sub-networks"
    )]
    pub(crate) fn from_asset(asset: VoiceAsset) -> Result<Self, Error> {
        let header = asset.header;
        if header.hidden == 0 || header.heads == 0 || !header.hidden.is_multiple_of(header.heads) {
            return Err(Error::invalid_asset("invalid hidden/heads dimensions"));
        }
        if header.n_ups == 0
            || header.n_resblocks == 0
            || !header.n_resblocks.is_multiple_of(header.n_ups)
        {
            return Err(Error::invalid_asset(
                "invalid decoder upsampler/resblock counts",
            ));
        }
        let tensors = &asset.tensors;
        let geoms = &asset.geometry;

        let emb_t = tensors
            .get("enc_p.emb.weight")
            .ok_or_else(|| Error::invalid_asset("missing `enc_p.emb.weight`"))?;
        if emb_t.dims.len() != 2 || emb_t.dims[1] != header.hidden {
            return Err(Error::invalid_asset("invalid `enc_p.emb.weight` shape"));
        }
        let n_vocab = emb_t.dims[0];
        let emb = emb_t.data.clone();

        let mut enc_layers = Vec::with_capacity(header.n_layers);
        for i in 0..header.n_layers {
            let attn = format!("enc_p.encoder.attn_layers.{i}");
            let ffn = format!("enc_p.encoder.ffn_layers.{i}");
            let wq = req_tensor(tensors, &format!("{attn}.conv_q.weight"))?;
            let wk = req_tensor(tensors, &format!("{attn}.conv_k.weight"))?;
            let wv = req_tensor(tensors, &format!("{attn}.conv_v.weight"))?;
            let bq = req_tensor(tensors, &format!("{attn}.conv_q.bias"))?;
            let bk = req_tensor(tensors, &format!("{attn}.conv_k.bias"))?;
            let bv = req_tensor(tensors, &format!("{attn}.conv_v.bias"))?;

            let mut fused_qkv_w = Vec::with_capacity(wq.len() + wk.len() + wv.len());
            fused_qkv_w.extend_from_slice(wq);
            fused_qkv_w.extend_from_slice(wk);
            fused_qkv_w.extend_from_slice(wv);

            let mut fused_qkv_b = Vec::with_capacity(bq.len() + bk.len() + bv.len());
            fused_qkv_b.extend_from_slice(bq);
            fused_qkv_b.extend_from_slice(bk);
            fused_qkv_b.extend_from_slice(bv);

            // VITS ONNX exports FFN padding as an external Pad node rather than
            // a Conv attribute, so restore same-padding `(k - 1) / 2` here.
            let mut ffn1 = ConvWeight::from_maps(tensors, geoms, &format!("{ffn}.conv_1"), false)?;
            ffn1.geom.pad = (ffn1.k - 1) / 2;
            let mut ffn2 = ConvWeight::from_maps(tensors, geoms, &format!("{ffn}.conv_2"), false)?;
            ffn2.geom.pad = (ffn2.k - 1) / 2;

            enc_layers.push(EncLayer {
                fused_qkv_w,
                fused_qkv_b,
                rel_k: req_tensor(tensors, &format!("{attn}.emb_rel_k"))?.to_vec(),
                rel_v: req_tensor(tensors, &format!("{attn}.emb_rel_v"))?.to_vec(),
                conv_o: ConvWeight::from_maps(tensors, geoms, &format!("{attn}.conv_o"), false)?,
                norm1: LayerNormWeight::from_map(
                    tensors,
                    &format!("enc_p.encoder.norm_layers_1.{i}"),
                )?,
                ffn1,
                ffn2,
                norm2: LayerNormWeight::from_map(
                    tensors,
                    &format!("enc_p.encoder.norm_layers_2.{i}"),
                )?,
            });
        }
        let enc_proj = ConvWeight::from_maps(tensors, geoms, "enc_p.proj", false)?;

        // Duration predictor
        let dp_pre = ConvWeight::from_maps(tensors, geoms, "dp.pre", false)?;
        let dp_convs = DdsStack::from_maps(tensors, geoms, "dp.convs")?;
        let dp_proj = ConvWeight::from_maps(tensors, geoms, "dp.proj", false)?;

        let mut dp_flows_vec = Vec::with_capacity(3);
        for flow_idx in [7usize, 5, 3] {
            let base = format!("dp.flows.{flow_idx}");
            dp_flows_vec.push(ConvFlow {
                pre: ConvWeight::from_maps(tensors, geoms, &format!("{base}.pre"), false)?,
                convs: DdsStack::from_maps(tensors, geoms, &format!("{base}.convs"))?,
                proj: ConvWeight::from_maps(tensors, geoms, &format!("{base}.proj"), false)?,
            });
        }
        let dp_flows: [ConvFlow; 3] = dp_flows_vec
            .try_into()
            .map_err(|_vec| Error::invalid_asset("expected 3 duration flows"))?;

        let m_slice = req_tensor(tensors, "dp.flows.0.m")?;
        let enl_slice = req_tensor(tensors, "dp.flows.0.exp_neg_logs")?;
        if m_slice.len() < 2 || enl_slice.len() < 2 {
            return Err(Error::invalid_asset(
                "duration affine parameters must have 2 elements",
            ));
        }
        let dp_affine_m = [m_slice[0], m_slice[1]];
        let dp_affine_exp_neg_logs = [enl_slice[0], enl_slice[1]];

        // Residual coupling flows (reverse order: 6, 4, 2, 0)
        let mut couplings = Vec::with_capacity(4);
        for flow_idx in [6usize, 4, 2, 0] {
            let base = format!("flow.flows.{flow_idx}");
            let mut ins = Vec::with_capacity(4);
            let mut rss = Vec::with_capacity(4);
            for i in 0..4 {
                ins.push(ConvWeight::from_maps(
                    tensors,
                    geoms,
                    &format!("{base}.enc.in_layers.{i}"),
                    false,
                )?);
                rss.push(ConvWeight::from_maps(
                    tensors,
                    geoms,
                    &format!("{base}.enc.res_skip_layers.{i}"),
                    false,
                )?);
            }
            couplings.push(CouplingFlow {
                pre: ConvWeight::from_maps(tensors, geoms, &format!("{base}.pre"), false)?,
                in_layers: ins
                    .try_into()
                    .map_err(|_vec| Error::invalid_asset("expected 4 WaveNet in_layers"))?,
                rs_layers: rss
                    .try_into()
                    .map_err(|_vec| Error::invalid_asset("expected 4 WaveNet res_skip_layers"))?,
                post: ConvWeight::from_maps(tensors, geoms, &format!("{base}.post"), false)?,
            });
        }
        let flow_couplings: [CouplingFlow; 4] = couplings
            .try_into()
            .map_err(|_vec| Error::invalid_asset("expected 4 coupling flows"))?;

        // HiFi-GAN decoder
        let dec_conv_pre = ConvWeight::from_maps(tensors, geoms, "dec.conv_pre", false)?;
        let mut dec_ups = Vec::with_capacity(header.n_ups);
        for i in 0..header.n_ups {
            dec_ups.push(ConvWeight::from_maps(
                tensors,
                geoms,
                &format!("dec.ups.{i}"),
                true,
            )?);
        }
        let mut dec_resblocks = Vec::with_capacity(header.n_resblocks);
        for i in 0..header.n_resblocks {
            let rb = format!("dec.resblocks.{i}");
            if header.resblock_type == 1 {
                let mut pairs = Vec::with_capacity(3);
                for c in 0..3 {
                    pairs.push((
                        ConvWeight::from_maps(tensors, geoms, &format!("{rb}.convs1.{c}"), false)?,
                        ConvWeight::from_maps(tensors, geoms, &format!("{rb}.convs2.{c}"), false)?,
                    ));
                }
                let boxed: Box<[(ConvWeight, ConvWeight); 3]> = Box::new(
                    pairs
                        .try_into()
                        .map_err(|_vec| Error::invalid_asset("expected 3 ResBlock1 conv pairs"))?,
                );
                dec_resblocks.push(ResBlock::Type1(boxed));
            } else {
                dec_resblocks.push(ResBlock::Type2([
                    ConvWeight::from_maps(tensors, geoms, &format!("{rb}.convs.0"), false)?,
                    ConvWeight::from_maps(tensors, geoms, &format!("{rb}.convs.1"), false)?,
                ]));
            }
        }
        let mut dec_conv_post = ConvWeight::from_maps(tensors, geoms, "dec.conv_post", false)?;

        // Fold the 1/rbs_per_up resblock average into the following linear layer's weights.
        #[expect(
            clippy::cast_precision_loss,
            reason = "rbs_per_up is small (typically 3) and exact in f32"
        )]
        let inv_rbs = 1.0f32 / (header.n_resblocks / header.n_ups) as f32;
        for up in dec_ups.iter_mut().skip(1) {
            for w in &mut up.w {
                *w *= inv_rbs;
            }
        }
        for w in &mut dec_conv_post.w {
            *w *= inv_rbs;
        }

        let defaults = VitsParams {
            noise_scale: f64::from(header.noise_scale),
            length_scale: f64::from(header.length_scale),
            noise_w: f64::from(header.noise_w),
            seed: 0,
        };

        Ok(Self {
            header,
            id_map: PhonemeIdMap::new(asset.phoneme_id_map),
            defaults,
            emb,
            n_vocab,
            enc_layers,
            enc_proj,
            dp_pre,
            dp_convs,
            dp_proj,
            dp_flows,
            dp_affine_m,
            dp_affine_exp_neg_logs,
            flow_couplings,
            dec_conv_pre,
            dec_ups,
            dec_resblocks,
            dec_conv_post,
        })
    }

    #[must_use]
    pub(crate) const fn sample_rate(&self) -> u32 {
        self.header.sample_rate
    }

    /// Synthesizes mono `f32` audio samples for a BOS/EOS-framed phoneme ID sequence.
    pub(crate) fn synthesize_ids(
        &self,
        ids: &[i64],
        params: VitsParams,
    ) -> Result<Vec<f32>, Error> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut rng = GaussRng::new(params.seed);
        let enc = self.text_encoder(ids)?;
        let w_ceil = self.durations(
            &enc.hidden,
            ids.len(),
            params.noise_w,
            params.length_scale,
            &mut rng,
        );
        let (m_exp, logs_exp, exp_len) =
            self.expand_prior(&enc.m_p, &enc.logs_p, ids.len(), &w_ceil);

        let mut z = if params.noise_scale > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "noise_scale and Gaussian draw convert from f64 RNG to f32 activations"
            )]
            let ns = params.noise_scale as f32;
            m_exp
                .iter()
                .zip(&logs_exp)
                .map(|(&m, &l)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "Gaussian draw truncated to f32 activation"
                    )]
                    let eps = rng.gauss() as f32;
                    (eps * l.exp()).mul_add(ns, m)
                })
                .collect()
        } else {
            m_exp
        };

        self.flow_reverse(&mut z, exp_len);
        Ok(self.decode(&z, exp_len))
    }

    // ---------------------------------------------------------------- stage 1

    fn text_encoder(&self, ids: &[i64]) -> Result<EncoderOutput, Error> {
        let hidden = self.header.hidden;
        let t_len = ids.len();
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "hidden dimension (<= 1024) is exact in f64; sqrt converts cleanly to f32"
        )]
        let emb_scale = (hidden as f64).sqrt() as f32;

        let mut x = vec![0.0f32; hidden * t_len];
        for (t, &raw_id) in ids.iter().enumerate() {
            let id = usize::try_from(raw_id)
                .map_err(|_err| Error::synthesis(format!("negative phoneme id {raw_id}")))?;
            if id >= self.n_vocab {
                return Err(Error::synthesis(format!(
                    "phoneme id {id} out of vocabulary range {}",
                    self.n_vocab
                )));
            }
            let row = &self.emb[id * hidden..(id + 1) * hidden];
            for (c, &val) in row.iter().enumerate() {
                x[c * t_len + t] = val * emb_scale;
            }
        }

        for layer in &self.enc_layers {
            let attn_out = self.rel_attention(layer, &x, t_len);
            for (dst, &val) in x.iter_mut().zip(&attn_out) {
                *dst += val;
            }
            x = layer.norm1.run(&x, hidden, t_len);

            let mut ffn_h = layer.ffn1.run_dense(&x, t_len);
            for v in &mut ffn_h {
                *v = v.max(0.0);
            }
            let ffn_out = layer.ffn2.run_dense(&ffn_h, t_len);
            for (dst, &val) in x.iter_mut().zip(&ffn_out) {
                *dst += val;
            }
            x = layer.norm2.run(&x, hidden, t_len);
        }

        let stats = self.enc_proj.run_dense(&x, t_len);
        let split = hidden * t_len;
        let m_p = stats[..split].to_vec();
        let logs_p = stats[split..].to_vec();
        Ok(EncoderOutput {
            m_p,
            logs_p,
            hidden: x,
        })
    }

    fn rel_attention(&self, layer: &EncLayer, x: &[f32], t_len: usize) -> Vec<f32> {
        let hidden = self.header.hidden;
        let heads = self.header.heads;
        let window = self.header.window;
        let hd = hidden / heads;
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim (<= 256) is exact in f64"
        )]
        let scale = 1.0 / (hd as f64).sqrt();

        let qkv = conv1d_k1(
            x,
            hidden,
            t_len,
            &layer.fused_qkv_w,
            Some(&layer.fused_qkv_b),
            3 * hidden,
        );

        let n_hd = heads * t_len * hd;
        let mut q = vec![0.0f32; n_hd];
        let mut kk = vec![0.0f32; n_hd];
        let mut vv = vec![0.0f32; n_hd];

        for h in 0..heads {
            for d in 0..hd {
                let cq = (h * hd + d) * t_len;
                let ck = (hidden + h * hd + d) * t_len;
                let cv = (2 * hidden + h * hd + d) * t_len;
                for t in 0..t_len {
                    let dst = (h * t_len + t) * hd + d;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "scaling q in f64 before rounding back to f32 matches Mercury"
                    )]
                    let qv = (f64::from(qkv[cq + t]) * scale) as f32;
                    q[dst] = qv;
                    kk[dst] = qkv[ck + t];
                    vv[dst] = qkv[cv + t];
                }
            }
        }

        let rel_keys = build_rel_table(&layer.rel_k, hd, t_len, window);
        let rel_vals = build_rel_table(&layer.rel_v, hd, t_len, window);

        let mut out = vec![0.0f32; hidden * t_len];
        let mut scores = vec![0.0f32; t_len];
        let mut row_out = vec![0.0f32; hd];

        for h in 0..heads {
            for i in 0..t_len {
                let qr = &q[(h * t_len + i) * hd..(h * t_len + i + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for (j, score_slot) in scores.iter_mut().enumerate() {
                    let kr = &kk[(h * t_len + j) * hd..(h * t_len + j + 1) * hd];
                    let mut s = 0.0f32;
                    if i.abs_diff(j) <= window {
                        let rr = &rel_keys[(j + t_len - 1 - i) * hd..(j + t_len - i) * hd];
                        for d in 0..hd {
                            s += qr[d] * (kr[d] + rr[d]);
                        }
                    } else {
                        for d in 0..hd {
                            s += qr[d] * kr[d];
                        }
                    }
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv_sum = 1.0 / sum;

                row_out.fill(0.0);
                for (j, &p) in scores.iter().enumerate() {
                    let w = p * inv_sum;
                    let vr = &vv[(h * t_len + j) * hd..(h * t_len + j + 1) * hd];
                    if i.abs_diff(j) <= window {
                        let rr = &rel_vals[(j + t_len - 1 - i) * hd..(j + t_len - i) * hd];
                        for d in 0..hd {
                            row_out[d] += w * (vr[d] + rr[d]);
                        }
                    } else {
                        for d in 0..hd {
                            row_out[d] += w * vr[d];
                        }
                    }
                }
                for (d, &val) in row_out.iter().enumerate() {
                    out[(h * hd + d) * t_len + i] = val;
                }
            }
        }

        layer.conv_o.run_dense(&out, t_len)
    }

    // ---------------------------------------------------------------- stage 2

    fn durations(
        &self,
        hidden_state: &[f32],
        t_len: usize,
        noise_w: f64,
        length_scale: f64,
        rng: &mut GaussRng,
    ) -> Vec<u32> {
        let hidden = self.header.hidden;
        let g = self.dp_pre.run_dense(hidden_state, t_len);
        let g = self.dp_convs.run(&g, None, hidden, t_len);
        let g = self.dp_proj.run_dense(&g, t_len);

        let mut z = if noise_w > 0.0 {
            (0..2 * t_len)
                .map(|_| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "Gaussian noise scaled by noise_w rounds to f32"
                    )]
                    let v = (rng.gauss() * noise_w) as f32;
                    v
                })
                .collect()
        } else {
            vec![0.0f32; 2 * t_len]
        };

        #[expect(
            clippy::cast_precision_loss,
            reason = "hidden dimension (<= 1024) is exact in f64"
        )]
        let filt_scale = 1.0 / (hidden as f64).sqrt();

        for flow in &self.dp_flows {
            // Flip 2 channels.
            let (c0, c1) = z.split_at_mut(t_len);
            c0.swap_with_slice(c1);

            let (z0, z1) = z.split_at_mut(t_len);
            let h = flow.pre.run_dense(z0, t_len);
            let h = flow.convs.run(&h, Some(&g), hidden, t_len);
            let params = flow.proj.run_dense(&h, t_len); // [29, t_len]

            for (t, z1_slot) in z1.iter_mut().enumerate() {
                let mut widths = [0.0f64; SPLINE_BINS];
                let mut heights = [0.0f64; SPLINE_BINS];
                let mut derivs = [0.0f64; SPLINE_BINS - 1];
                for b in 0..SPLINE_BINS {
                    widths[b] = f64::from(params[b * t_len + t]) * filt_scale;
                    heights[b] = f64::from(params[(SPLINE_BINS + b) * t_len + t]) * filt_scale;
                }
                for (b, d) in derivs.iter_mut().enumerate() {
                    *d = f64::from(params[(2 * SPLINE_BINS + b) * t_len + t]);
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "inverse spline output rounded from f64 to f32 activation"
                )]
                let mapped =
                    rq_spline_inverse(f64::from(*z1_slot), &widths, &heights, &derivs) as f32;
                *z1_slot = mapped;
            }
        }

        // Final channel flip before ElementwiseAffine reverse.
        let (c0, c1) = z.split_at_mut(t_len);
        c0.swap_with_slice(c1);

        // Only channel 0 (`logw`) is consumed after ElementwiseAffine reverse.
        let m0 = self.dp_affine_m[0];
        let enl0 = self.dp_affine_exp_neg_logs[0];
        z[..t_len]
            .iter()
            .map(|&v| {
                let logw = (v - m0) * enl0;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped non-negative frame count per phoneme"
                )]
                let frames = (f64::from(logw).exp() * length_scale).ceil().max(0.0) as u32;
                frames
            })
            .collect()
    }

    // ---------------------------------------------------------------- stage 3

    fn expand_prior(
        &self,
        m_p: &[f32],
        logs_p: &[f32],
        t_len: usize,
        w_ceil: &[u32],
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let mut indices = Vec::new();
        for (i, &w) in w_ceil.iter().enumerate() {
            for _ in 0..w {
                indices.push(i);
            }
        }
        if indices.is_empty() {
            indices.push(0);
        }
        let hidden = self.header.hidden;
        let n = indices.len();
        let mut m_exp = vec![0.0f32; hidden * n];
        let mut logs_exp = vec![0.0f32; hidden * n];
        for c in 0..hidden {
            let m_src = &m_p[c * t_len..(c + 1) * t_len];
            let l_src = &logs_p[c * t_len..(c + 1) * t_len];
            let m_dst = &mut m_exp[c * n..(c + 1) * n];
            let l_dst = &mut logs_exp[c * n..(c + 1) * n];
            for (dst_t, &src_t) in indices.iter().enumerate() {
                m_dst[dst_t] = m_src[src_t];
                l_dst[dst_t] = l_src[src_t];
            }
        }
        (m_exp, logs_exp, n)
    }

    fn flow_reverse(&self, z: &mut [f32], len: usize) {
        let hidden = self.header.hidden;
        let half = hidden / 2;

        for coupling in &self.flow_couplings {
            // Channel flip across `hidden`.
            for lo in 0..half {
                let hi = hidden - 1 - lo;
                let (a, b) = z.split_at_mut(hi * len);
                a[lo * len..lo * len + len].swap_with_slice(&mut b[..len]);
            }

            let (x0, x1) = z.split_at_mut(half * len);
            let mut h = coupling.pre.run_dense(x0, len);
            let mut skip = vec![0.0f32; hidden * len];
            let mut acts = vec![0.0f32; hidden * len];

            for i in 0..4 {
                let a = coupling.in_layers[i].run_dense(&h, len);
                let (gt, gs) = a.split_at(hidden * len);
                for ((dst, &tv), &sv) in acts.iter_mut().zip(gt).zip(gs) {
                    *dst = tv.tanh() * (1.0 / (1.0 + (-sv).exp()));
                }
                let rs = coupling.rs_layers[i].run_dense(&acts, len);
                if i < 3 {
                    let (r_part, s_part) = rs.split_at(hidden * len);
                    for (hv, &rv) in h.iter_mut().zip(r_part) {
                        *hv += rv;
                    }
                    for (sv, &rv) in skip.iter_mut().zip(s_part) {
                        *sv += rv;
                    }
                } else {
                    for (sv, &rv) in skip.iter_mut().zip(&rs) {
                        *sv += rv;
                    }
                }
            }

            let m = coupling.post.run_dense(&skip, len);
            for (xv, &mv) in x1.iter_mut().zip(&m) {
                *xv -= mv;
            }
        }
    }

    // ---------------------------------------------------------------- stage 4

    fn decode(&self, z: &[f32], len: usize) -> Vec<f32> {
        let (mut x, mut len) = self.dec_conv_pre.run_direct(z, len);
        let rbs_per_up = self.dec_resblocks.len() / self.dec_ups.len();

        for (up_i, up) in self.dec_ups.iter().enumerate() {
            leaky_relu_inplace(&mut x, HIFI_LEAKY_SLOPE);
            let (xu, lu) = up.run_transpose(&x, len);
            x = xu;
            len = lu;

            let mut lx = vec![0.0f32; x.len()];
            leaky_relu_into(&x, &mut lx, HIFI_LEAKY_SLOPE);
            let mut scratch = vec![0.0f32; x.len()];
            let mut acc: Option<Vec<f32>> = None;

            for rb in &self.dec_resblocks[up_i * rbs_per_up..(up_i + 1) * rbs_per_up] {
                let mut y = x.clone();
                match rb {
                    ResBlock::Type2([c0, c1]) => {
                        c0.run_direct_into(&lx, len, &mut y);
                        leaky_relu_into(&y, &mut scratch, HIFI_LEAKY_SLOPE);
                        c1.run_direct_into(&scratch, len, &mut y);
                    }
                    ResBlock::Type1(pairs) => {
                        for (idx, (c1, c2)) in pairs.iter().enumerate() {
                            let (mut t, _) = if idx == 0 {
                                c1.run_direct(&lx, len)
                            } else {
                                leaky_relu_into(&y, &mut scratch, HIFI_LEAKY_SLOPE);
                                c1.run_direct(&scratch, len)
                            };
                            leaky_relu_inplace(&mut t, HIFI_LEAKY_SLOPE);
                            c2.run_direct_into(&t, len, &mut y);
                        }
                    }
                }
                match &mut acc {
                    Some(a) => {
                        for (av, &yv) in a.iter_mut().zip(&y) {
                            *av += yv;
                        }
                    }
                    None => acc = Some(y),
                }
            }
            if let Some(next_x) = acc {
                x = next_x;
            }
        }

        leaky_relu_inplace(&mut x, HIFI_FINAL_LEAKY_SLOPE);
        let (mut audio, _) = self.dec_conv_post.run_direct(&x, len);
        for sample in &mut audio {
            *sample = sample.tanh();
        }
        audio
    }
}

fn req_tensor<'a>(
    tensors: &'a HashMap<String, TensorData>,
    name: &str,
) -> Result<&'a [f32], Error> {
    tensors
        .get(name)
        .map(|t| t.data.as_slice())
        .ok_or_else(|| Error::invalid_asset(format!("missing tensor `{name}`")))
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "relative table indices are bounded by 2*t_len and 2*window+1"
)]
fn build_rel_table(emb: &[f32], hd: usize, t_len: usize, window: usize) -> Vec<f32> {
    let span = 2 * t_len - 1;
    let mut rows = vec![0.0f32; span * hd];
    let max_idx = (2 * window + 1) as isize;
    for r in 0..span {
        let centered = r as isize - (t_len as isize - 1) + window as isize;
        if (0..max_idx).contains(&centered) {
            let base = centered as usize * hd;
            rows[r * hd..(r + 1) * hd].copy_from_slice(&emb[base..base + hd]);
        }
    }
    rows
}

/// Inverse monotonic rational-quadratic spline with linear tails (Durkan et al.).
#[expect(
    clippy::cast_precision_loss,
    reason = "SPLINE_BINS == 10 is exact in f64"
)]
fn rq_spline_inverse(
    y: f64,
    uw: &[f64; SPLINE_BINS],
    uh: &[f64; SPLINE_BINS],
    ud: &[f64; SPLINE_BINS - 1],
) -> f64 {
    if !(-SPLINE_TAIL..=SPLINE_TAIL).contains(&y) {
        return y;
    }

    let norm = |u: &[f64; SPLINE_BINS]| -> [f64; SPLINE_BINS] {
        let m = u.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut exps = [0.0f64; SPLINE_BINS];
        let mut sum = 0.0f64;
        for (dst, &v) in exps.iter_mut().zip(u) {
            let e = (v - m).exp();
            *dst = e;
            sum += e;
        }
        let scale = MIN_BIN.mul_add(-(SPLINE_BINS as f64), 1.0) / sum;
        for dst in &mut exps {
            *dst = (*dst).mul_add(scale, MIN_BIN);
        }
        exps
    };

    let widths = norm(uw);
    let heights = norm(uh);
    let span = 2.0 * SPLINE_TAIL;

    let mut cw = [-SPLINE_TAIL; SPLINE_BINS + 1];
    let mut ch = [-SPLINE_TAIL; SPLINE_BINS + 1];
    for b in 0..SPLINE_BINS {
        cw[b + 1] = widths[b].mul_add(span, cw[b]);
        ch[b + 1] = heights[b].mul_add(span, ch[b]);
    }
    cw[SPLINE_BINS] = SPLINE_TAIL;
    ch[SPLINE_BINS] = SPLINE_TAIL;

    let deriv = |k: usize| -> f64 {
        if k == 0 || k == SPLINE_BINS {
            1.0
        } else {
            MIN_DERIV + softplus(ud[k - 1])
        }
    };

    let bin = match ch.partition_point(|&edge| edge <= y) {
        0 => 0,
        p => (p - 1).min(SPLINE_BINS - 1),
    };
    let (x_k, y_k) = (cw[bin], ch[bin]);
    let w_k = cw[bin + 1] - x_k;
    let h_k = ch[bin + 1] - y_k;
    let delta = h_k / w_k;
    let (d0, d1) = (deriv(bin), deriv(bin + 1));
    let dy = y - y_k;
    let a = dy.mul_add(2.0f64.mul_add(-delta, d0 + d1), h_k * (delta - d0));
    let b = h_k.mul_add(d0, -(dy * 2.0f64.mul_add(-delta, d0 + d1)));
    let c = -delta * dy;
    let disc = b.mul_add(b, -(4.0 * a * c)).max(0.0);
    let theta = 2.0 * c / (-b - disc.sqrt());
    theta.mul_add(w_k, x_k)
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Deterministic xorshift64* + Box-Muller Gaussian RNG matching Mercury's `--seed`.
struct GaussRng {
    state: u64,
    spare: Option<f64>,
}

impl GaussRng {
    const fn new(seed: u64) -> Self {
        Self {
            // Golden-ratio Weyl constant avoids zero-state degeneracy on seed 0.
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            spare: None,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "top 53 bits of u64 map uniformly to IEEE-754 f64 significand"
    )]
    fn uniform(&mut self) -> f64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let bits = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (2.0 * std::f64::consts::PI * u2).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}
