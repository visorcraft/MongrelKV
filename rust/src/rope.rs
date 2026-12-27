//! FP64-accumulated RoPE position rebasing for cached attention keys.
//!
//! Supports three canonical pairing/frequency conventions:
//! - [`RopeStyle::Gemma4Proportional`]: split-half pairs `(j, j + head_dim / 2)`
//!   for `j in 0..(rope_dim / 2)` using denominator `head_dim` (`rope_base ** (-(2*j) / head_dim)`),
//!   preserving all unrotated coordinates bit-for-bit.
//! - [`RopeStyle::NeoX`]: split-half pairs `(j, j + rope_dim / 2)` for
//!   `j in 0..(rope_dim / 2)` using denominator `rope_dim`.
//! - [`RopeStyle::Norm`]: interleaved pairs `(2*j, 2*j + 1)` for
//!   `j in 0..(rope_dim / 2)` using denominator `rope_dim`.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Supported RoPE pairing and frequency-denominator layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RopeStyle {
    #[serde(rename = "gemma4_proportional")]
    Gemma4Proportional,
    #[serde(rename = "neox")]
    NeoX,
    #[serde(rename = "norm")]
    Norm,
}

impl RopeStyle {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gemma4Proportional => "gemma4_proportional",
            Self::NeoX => "neox",
            Self::Norm => "norm",
        }
    }
}

/// Precomputed FP64 `(cos, sin)` delta-rotation table reusable across all tokens,
/// KV heads, and layers sharing `(delta_pos, head_dim, rope_dim, rope_base, style)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialRopeDeltaTable {
    pub delta_pos: i128,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub style: RopeStyle,
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl PartialRopeDeltaTable {
    /// Precompute a Gemma4 proportional split-half delta table (`freq_scale = 1.0`).
    pub fn new(delta_pos: i128, head_dim: usize, rope_dim: usize, rope_base: f64) -> Result<Self> {
        Self::new_with_options(
            delta_pos,
            head_dim,
            rope_dim,
            rope_base,
            RopeStyle::Gemma4Proportional,
            1.0,
            None,
        )
    }

    /// Precompute a delta table for any [`RopeStyle`] with optional `freq_scale`
    /// and per-pair `freq_factors`.
    pub fn new_with_options(
        delta_pos: i128,
        head_dim: usize,
        rope_dim: usize,
        rope_base: f64,
        style: RopeStyle,
        freq_scale: f64,
        freq_factors: Option<&[f64]>,
    ) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Error::Validation(format!(
                "invalid head_dim={head_dim}: must be non-zero and even"
            )));
        }
        if !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
            return Err(Error::Validation(format!(
                "invalid rope_dim={rope_dim} for head_dim={head_dim}: must be even and <= head_dim"
            )));
        }
        if !rope_base.is_finite() || rope_base <= 1.0 {
            return Err(Error::Validation(format!(
                "invalid rope_base={rope_base}: must be finite and > 1.0"
            )));
        }
        if !freq_scale.is_finite() || freq_scale <= 0.0 {
            return Err(Error::Validation(format!(
                "invalid freq_scale={freq_scale}: must be finite and > 0.0"
            )));
        }
        let pairs = rope_dim / 2;
        if let Some(factors) = freq_factors {
            if factors.len() != pairs {
                return Err(Error::Validation(format!(
                    "freq_factors length {} != rope_dim / 2 ({pairs})",
                    factors.len()
                )));
            }
            for (j, &f) in factors.iter().enumerate() {
                if !f.is_finite() || f <= 0.0 {
                    return Err(Error::Validation(format!(
                        "freq_factors[{j}] = {f} must be finite and > 0.0"
                    )));
                }
            }
        }

        let denom = match style {
            RopeStyle::Gemma4Proportional => head_dim as f64,
            RopeStyle::NeoX | RopeStyle::Norm => {
                if rope_dim == 0 {
                    1.0
                } else {
                    rope_dim as f64
                }
            }
        };

        let mut cos = Vec::with_capacity(pairs);
        let mut sin = Vec::with_capacity(pairs);
        let dp = delta_pos as f64;
        for j in 0..pairs {
            let exponent = -(2.0 * (j as f64)) / denom;
            let mut inv_freq = rope_base.powf(exponent) * freq_scale;
            if let Some(factors) = freq_factors {
                inv_freq /= factors[j];
            }
            let theta = dp * inv_freq;
            let (sin_t, cos_t) = theta.sin_cos();
            cos.push(cos_t);
            sin.push(sin_t);
        }

        Ok(Self {
            delta_pos,
            head_dim,
            rope_dim,
            style,
            cos,
            sin,
        })
    }

    /// Apply rotation in-place to one `head_dim`-wide key vector.
    ///
    /// Preserves all unrotated dimensions bit-for-bit. Fails closed on non-finite values.
    pub fn apply_in_place(&self, key: &mut [f32]) -> Result<()> {
        if key.len() != self.head_dim {
            return Err(Error::Validation(format!(
                "key len {} does not match table head_dim {}",
                key.len(),
                self.head_dim
            )));
        }
        if key.iter().any(|v| !v.is_finite()) {
            return Err(Error::Validation(
                "RoPE rebase input contains non-finite FP32 value".into(),
            ));
        }
        if self.delta_pos == 0 || self.rope_dim == 0 {
            return Ok(());
        }
        let pairs = self.cos.len();
        match self.style {
            RopeStyle::Gemma4Proportional => {
                let half = self.head_dim / 2;
                for j in 0..pairs {
                    let x0 = key[j] as f64;
                    let x1 = key[j + half] as f64;
                    let c = self.cos[j];
                    let s = self.sin[j];
                    let y0 = (x0 * c - x1 * s) as f32;
                    let y1 = (x0 * s + x1 * c) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(Error::Validation(
                            "RoPE rebase produced non-finite value".into(),
                        ));
                    }
                    key[j] = y0;
                    key[j + half] = y1;
                }
            }
            RopeStyle::NeoX => {
                let half = self.rope_dim / 2;
                for j in 0..pairs {
                    let x0 = key[j] as f64;
                    let x1 = key[j + half] as f64;
                    let c = self.cos[j];
                    let s = self.sin[j];
                    let y0 = (x0 * c - x1 * s) as f32;
                    let y1 = (x0 * s + x1 * c) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(Error::Validation(
                            "RoPE rebase produced non-finite value".into(),
                        ));
                    }
                    key[j] = y0;
                    key[j + half] = y1;
                }
            }
            RopeStyle::Norm => {
                for j in 0..pairs {
                    let i0 = 2 * j;
                    let i1 = i0 + 1;
                    let x0 = key[i0] as f64;
                    let x1 = key[i1] as f64;
                    let c = self.cos[j];
                    let s = self.sin[j];
                    let y0 = (x0 * c - x1 * s) as f32;
                    let y1 = (x0 * s + x1 * c) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(Error::Validation(
                            "RoPE rebase produced non-finite value".into(),
                        ));
                    }
                    key[i0] = y0;
                    key[i1] = y1;
                }
            }
        }
        Ok(())
    }

    /// Apply rotation in-place across a contiguous `[n_tokens, n_kv_heads, head_dim]`
    /// key buffer.
    pub fn apply_batch_in_place(&self, keys: &mut [f32]) -> Result<()> {
        if !keys.len().is_multiple_of(self.head_dim) {
            return Err(Error::Validation(format!(
                "keys len {} not divisible by head_dim {}",
                keys.len(),
                self.head_dim
            )));
        }
        for chunk in keys.chunks_exact_mut(self.head_dim) {
            self.apply_in_place(chunk)?;
        }
        Ok(())
    }
}

/// Rebase a single `head_dim`-wide key vector from `old_pos` to `new_pos`.
pub fn rebase_rope_key(
    key: &[f32],
    old_pos: usize,
    new_pos: usize,
    rope_dim: usize,
    rope_base: f64,
    style: RopeStyle,
) -> Result<Vec<f32>> {
    let delta_pos = (new_pos as i128) - (old_pos as i128);
    let table = PartialRopeDeltaTable::new_with_options(
        delta_pos,
        key.len(),
        rope_dim,
        rope_base,
        style,
        1.0,
        None,
    )?;
    let mut out = key.to_vec();
    table.apply_in_place(&mut out)?;
    Ok(out)
}

/// Rebase a contiguous `[n_tokens, n_kv_heads, head_dim]` FP32 key buffer by `delta_pos`,
/// enforcing fail-closed guards for post-RoPE K-norm and YaRN `ext_factor`.
#[allow(clippy::too_many_arguments)]
pub fn rebase_rope_keys_f32(
    keys: &[f32],
    head_dim: usize,
    delta_pos: i128,
    rope_dim: usize,
    rope_base: f64,
    style: RopeStyle,
    freq_scale: f64,
    freq_factors: Option<&[f64]>,
    has_k_norm_after_rope: bool,
    ext_factor: f64,
) -> Result<Vec<f32>> {
    if !ext_factor.is_finite() {
        return Err(Error::Validation("ext_factor must be finite".into()));
    }
    if delta_pos != 0 && has_k_norm_after_rope {
        return Err(Error::Validation(
            "non-zero RoPE delta is unsupported when K-norm is applied after RoPE".into(),
        ));
    }
    if delta_pos != 0 && ext_factor != 0.0 {
        return Err(Error::Validation(
            "non-zero RoPE delta is unsupported when YaRN ext_factor != 0".into(),
        ));
    }
    let table = PartialRopeDeltaTable::new_with_options(
        delta_pos,
        head_dim,
        rope_dim,
        rope_base,
        style,
        freq_scale,
        freq_factors,
    )?;
    let mut out = keys.to_vec();
    table.apply_batch_in_place(&mut out)?;
    Ok(out)
}
