// Rust guideline compliant 2026-02-21

//! Pure-Rust safe DSP and linear-algebra kernels for VITS inference.
//!
//! Every kernel operates directly on channel-major `[C, T]` `&[f32]` slices
//! with `#![forbid(unsafe_code)]`, using cache-friendly row-blocked FMA loops
//! that LLVM auto-vectorizes across x86-64 AVX2/AVX-512 and `AArch64` NEON.

/// Cache-friendly matrix multiply `C[rows, cols] = lhs[rows, inner] * rhs[inner, cols]`
/// with optional per-row bias addition (`bias[rows]`).
///
/// Uses 4-row register blocking over contiguous `cols` slices so each `rhs` row
/// load feeds four independent FMA streams.
pub(crate) fn matmul_bias(
    lhs: &[f32],
    rows: usize,
    inner: usize,
    rhs: &[f32],
    cols: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    debug_assert_eq!(lhs.len(), rows * inner);
    debug_assert_eq!(rhs.len(), inner * cols);

    let mut out = vec![0.0f32; rows * cols];
    if let Some(bv) = bias {
        for (row_idx, row) in out.chunks_exact_mut(cols).enumerate() {
            row.fill(bv[row_idx]);
        }
    }

    let mut row_idx = 0usize;
    while row_idx + 4 <= rows {
        let (r0, rest) = out[row_idx * cols..].split_at_mut(cols);
        let (r1, rest) = rest.split_at_mut(cols);
        let (r2, rest) = rest.split_at_mut(cols);
        let r3 = &mut rest[..cols];

        let a0 = &lhs[row_idx * inner..(row_idx + 1) * inner];
        let a1 = &lhs[(row_idx + 1) * inner..(row_idx + 2) * inner];
        let a2 = &lhs[(row_idx + 2) * inner..(row_idx + 3) * inner];
        let a3 = &lhs[(row_idx + 3) * inner..(row_idx + 4) * inner];

        for kk in 0..inner {
            let v0 = a0[kk];
            let v1 = a1[kk];
            let v2 = a2[kk];
            let v3 = a3[kk];
            let brow = &rhs[kk * cols..(kk + 1) * cols];
            for col_idx in 0..cols {
                let bv = brow[col_idx];
                r0[col_idx] += v0 * bv;
                r1[col_idx] += v1 * bv;
                r2[col_idx] += v2 * bv;
                r3[col_idx] += v3 * bv;
            }
        }
        row_idx += 4;
    }

    while row_idx < rows {
        let dst = &mut out[row_idx * cols..(row_idx + 1) * cols];
        let arow = &lhs[row_idx * inner..(row_idx + 1) * inner];
        for (kk, &av) in arow.iter().enumerate() {
            let brow = &rhs[kk * cols..(kk + 1) * cols];
            for (d, &bv) in dst.iter_mut().zip(brow) {
                *d += av * bv;
            }
        }
        row_idx += 1;
    }

    out
}

/// 1x1 convolution (`[C_in, T] -> [C_out, T]`) via `matmul_bias`.
#[inline]
pub(crate) fn conv1d_k1(
    x: &[f32],
    c_in: usize,
    t: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
) -> Vec<f32> {
    matmul_bias(w, c_out, c_in, x, t, bias)
}

/// Same-padded dense `conv1d` (`dilation = 1`, `stride = 1`) via memcpy im2col + GEMM.
#[expect(
    clippy::too_many_arguments,
    reason = "kernel takes flat slice geometry directly without heap indirection"
)]
pub(crate) fn conv1d_im2col_gemm(
    x: &[f32],
    c_in: usize,
    t: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    k: usize,
    pad: usize,
) -> Vec<f32> {
    if k == 1 && pad == 0 {
        return conv1d_k1(x, c_in, t, w, bias, c_out);
    }
    let l_out = t + 2 * pad + 1 - k;
    let mut cols = vec![0.0f32; c_in * k * l_out];
    for ci in 0..c_in {
        let src = &x[ci * t..(ci + 1) * t];
        for j in 0..k {
            let dst = &mut cols[(ci * k + j) * l_out..(ci * k + j + 1) * l_out];
            let lo = pad.saturating_sub(j);
            let hi = l_out.min((t + pad).saturating_sub(j));
            if lo < hi {
                dst[lo..hi].copy_from_slice(&src[lo + j - pad..hi + j - pad]);
            }
        }
    }
    matmul_bias(w, c_out, c_in * k, &cols, l_out, bias)
}

/// Direct dilated `conv1d` that accumulates `out += conv(x)` using 4-row register blocking.
///
/// Used by the HiFi-GAN vocoder where sequence lengths reach 50k+ samples and
/// im2col would allocate tens of megabytes per layer.
#[expect(
    clippy::too_many_arguments,
    reason = "kernel takes flat slice geometry directly without heap indirection"
)]
pub(crate) fn conv1d_direct_into(
    x: &[f32],
    c_in: usize,
    len: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    k: usize,
    pad: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let l_out = len + 2 * pad - dilation * (k - 1);
    debug_assert_eq!(out.len(), c_out * l_out);

    if let Some(bv) = bias {
        for (co, row) in out.chunks_exact_mut(l_out).enumerate() {
            let b = bv[co];
            for v in row {
                *v += b;
            }
        }
    }

    // Tile time into L2-resident slabs (~32 KiB per slab across active rows).
    let block_t = 4096usize;
    let mut co = 0usize;
    while co + 4 <= c_out {
        let (r0, rest) = out[co * l_out..].split_at_mut(l_out);
        let (r1, rest) = rest.split_at_mut(l_out);
        let (r2, rest) = rest.split_at_mut(l_out);
        let r3 = &mut rest[..l_out];

        let mut t0 = 0usize;
        while t0 < l_out {
            let t1 = (t0 + block_t).min(l_out);
            for ci in 0..c_in {
                let xrow = &x[ci * len..(ci + 1) * len];
                for j in 0..k {
                    let off = j * dilation;
                    let lo = t0.max(pad.saturating_sub(off));
                    let hi = t1.min((len + pad).saturating_sub(off));
                    if lo >= hi {
                        continue;
                    }
                    let w0 = w[(co * c_in + ci) * k + j];
                    let w1 = w[((co + 1) * c_in + ci) * k + j];
                    let w2 = w[((co + 2) * c_in + ci) * k + j];
                    let w3 = w[((co + 3) * c_in + ci) * k + j];

                    let src = &xrow[lo + off - pad..hi + off - pad];
                    let d0 = &mut r0[lo..hi];
                    let d1 = &mut r1[lo..hi];
                    let d2 = &mut r2[lo..hi];
                    let d3 = &mut r3[lo..hi];
                    for idx in 0..src.len() {
                        let s = src[idx];
                        d0[idx] += w0 * s;
                        d1[idx] += w1 * s;
                        d2[idx] += w2 * s;
                        d3[idx] += w3 * s;
                    }
                }
            }
            t0 = t1;
        }
        co += 4;
    }

    while co < c_out {
        let acc = &mut out[co * l_out..(co + 1) * l_out];
        for ci in 0..c_in {
            let xrow = &x[ci * len..(ci + 1) * len];
            for j in 0..k {
                let off = j * dilation;
                let lo = pad.saturating_sub(off);
                let hi = l_out.min((len + pad).saturating_sub(off));
                if lo >= hi {
                    continue;
                }
                let wcoef = w[(co * c_in + ci) * k + j];
                let src = &xrow[lo + off - pad..hi + off - pad];
                for (a, &s) in acc[lo..hi].iter_mut().zip(src) {
                    *a += wcoef * s;
                }
            }
        }
        co += 1;
    }
}

/// Phase-decomposed `ConvTranspose1d` (`[C_in, L] -> [C_out, L_out]`) with contiguous inner loops.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "phase offset arithmetic is bounded by model kernel/stride/length dimensions"
)]
pub(crate) fn conv_transpose1d(
    x: &[f32],
    c_in: usize,
    len: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    k: usize,
    pad: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    let l_out = (len - 1) * stride + k - 2 * pad;
    let mut out = vec![0.0f32; c_out * l_out];
    let mut phase_acc = vec![0.0f32; l_out / stride + 1];

    for co in 0..c_out {
        let row = &mut out[co * l_out..(co + 1) * l_out];
        if let Some(bv) = bias {
            row.fill(bv[co]);
        }
        for phase in 0..stride {
            let n_phase = (l_out + stride - 1 - phase) / stride;
            phase_acc[..n_phase].fill(0.0);
            for ci in 0..c_in {
                let xrow = &x[ci * len..(ci + 1) * len];
                let wrow = &w[(ci * c_out + co) * k..(ci * c_out + co + 1) * k];
                for (j, &wcoef) in wrow.iter().enumerate() {
                    if (j + stride * k).wrapping_sub(pad) % stride != phase % stride {
                        continue;
                    }
                    let d = (phase as isize + pad as isize - j as isize) / stride as isize;
                    let n_lo = (-d).max(0) as usize;
                    let n_hi = n_phase.min((len as isize - d).max(0) as usize);
                    if n_lo >= n_hi {
                        continue;
                    }
                    let src = &xrow[(n_lo as isize + d) as usize..(n_hi as isize + d) as usize];
                    for (a, &s) in phase_acc[n_lo..n_hi].iter_mut().zip(src) {
                        *a += wcoef * s;
                    }
                }
            }
            for (n, &v) in phase_acc[..n_phase].iter().enumerate() {
                row[n * stride + phase] += v;
            }
        }
    }
    (out, l_out)
}

/// Depthwise 1D convolution (`groups == channels`).
#[expect(
    clippy::too_many_arguments,
    reason = "kernel takes flat slice geometry directly without heap indirection"
)]
pub(crate) fn conv1d_depthwise(
    x: &[f32],
    channels: usize,
    len: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    pad: usize,
    dilation: usize,
) -> (Vec<f32>, usize) {
    let l_out = len + 2 * pad - dilation * (k - 1);
    let mut out = vec![0.0f32; channels * l_out];
    for c in 0..channels {
        let acc = &mut out[c * l_out..(c + 1) * l_out];
        if let Some(bv) = bias {
            acc.fill(bv[c]);
        }
        let xrow = &x[c * len..(c + 1) * len];
        for j in 0..k {
            let off = j * dilation;
            let lo = pad.saturating_sub(off);
            let hi = l_out.min((len + pad).saturating_sub(off));
            if lo >= hi {
                continue;
            }
            let wcoef = w[c * k + j];
            let src = &xrow[lo + off - pad..hi + off - pad];
            for (a, &s) in acc[lo..hi].iter_mut().zip(src) {
                *a += wcoef * s;
            }
        }
    }
    (out, l_out)
}

/// Channel-wise `LayerNorm` over `[C, T]` with f64 mean/variance accumulation.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "channel count C <= 1024 is exact in f64; final cast rounds normalized f64 back to f32"
)]
pub(crate) fn layer_norm(
    x: &[f32],
    c: usize,
    t: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t];
    let c_f64 = c as f64;
    for i in 0..t {
        let mut mean = 0.0f64;
        for ci in 0..c {
            mean += f64::from(x[ci * t + i]);
        }
        mean /= c_f64;
        let mut var = 0.0f64;
        for ci in 0..c {
            let d = f64::from(x[ci * t + i]) - mean;
            var += d * d;
        }
        var /= c_f64;
        let denom = (var + eps).sqrt();
        for ci in 0..c {
            let norm = ((f64::from(x[ci * t + i]) - mean) / denom) as f32;
            out[ci * t + i] = norm.mul_add(gamma[ci], beta[ci]);
        }
    }
    out
}

/// Exact-erf GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) via Abramowitz & Stegun 7.1.26.
pub(crate) fn gelu_erf(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| 0.5 * v * (1.0 + erf_as(v * std::f32::consts::FRAC_1_SQRT_2)))
        .collect()
}

/// Abramowitz & Stegun 7.1.26 erf approximation (`|error| <= 1.5e-7`).
#[inline]
fn erf_as(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / 0.327_591_1f32.mul_add(ax, 1.0);
    let poly = 1.061_405_4f32
        .mul_add(t, -1.453_152_1)
        .mul_add(t, 1.421_413_8)
        .mul_add(t, -0.284_496_72)
        .mul_add(t, 0.254_829_6)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// In-place branchless leaky `ReLU`.
#[inline]
pub(crate) fn leaky_relu_inplace(x: &mut [f32], slope: f32) {
    for v in x {
        *v = v.max(0.0) + slope * v.min(0.0);
    }
}

/// Out-of-place branchless leaky `ReLU`.
#[inline]
pub(crate) fn leaky_relu_into(x: &[f32], out: &mut [f32], slope: f32) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v.max(0.0) + slope * v.min(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_and_direct_conv_agree_on_k1() {
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
        let weights = vec![0.5, -0.25, 1.0, 0.75, -1.0, 0.2, 0.3, 0.4, 0.1, -0.5]; // [5, 2, 1]
        let bias = vec![0.1, -0.2, 0.3, -0.4, 0.5];
        let via_gemm = conv1d_k1(&input, 2, 3, &weights, Some(&bias), 5);
        let mut via_direct = vec![0.0f32; 5 * 3];
        conv1d_direct_into(
            &input,
            2,
            3,
            &weights,
            Some(&bias),
            5,
            1,
            0,
            1,
            &mut via_direct,
        );
        for (x1, x2) in via_gemm.iter().zip(&via_direct) {
            assert!((x1 - x2).abs() < 1e-6, "{x1} vs {x2}");
        }
    }
}
