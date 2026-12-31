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

/// Maximum exact IEEE-754 FP64 integer position delta (`2^53 - 1`).
pub const MAX_ROPE_DELTA_POS: i128 = (1i128 << 53) - 1;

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

fn validate_rope_options(
    delta_pos: i128,
    head_dim: usize,
    rope_dim: usize,
    rope_base: f64,
    freq_scale: f64,
    freq_factors: Option<&[f64]>,
) -> Result<f64> {
    if delta_pos.abs() > MAX_ROPE_DELTA_POS {
        return Err(Error::Validation(format!(
            "delta_pos={delta_pos} exceeds exact FP64 integer bound +/-{MAX_ROPE_DELTA_POS}"
        )));
    }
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
    let dp_scaled = (delta_pos as f64) * freq_scale;
    if !dp_scaled.is_finite() {
        return Err(Error::Validation(
            "RoPE delta_pos * freq_scale overflowed FP64".into(),
        ));
    }
    Ok(dp_scaled)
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
        let dp_scaled = validate_rope_options(
            delta_pos,
            head_dim,
            rope_dim,
            rope_base,
            freq_scale,
            freq_factors,
        )?;
        let pairs = rope_dim / 2;

        let mut cos = Vec::new();
        let mut sin = Vec::new();
        cos.try_reserve_exact(pairs)
            .map_err(|e| Error::Validation(format!("RoPE cos table alloc failed: {e}")))?;
        sin.try_reserve_exact(pairs)
            .map_err(|e| Error::Validation(format!("RoPE sin table alloc failed: {e}")))?;

        if delta_pos == 0 {
            cos.resize(pairs, 1.0);
            sin.resize(pairs, 0.0);
            return Ok(Self {
                delta_pos,
                head_dim,
                rope_dim,
                style,
                cos,
                sin,
            });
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

        for j in 0..pairs {
            let exponent = -(2.0 * (j as f64)) / denom;
            let mut theta = dp_scaled * rope_base.powf(exponent);
            if let Some(factors) = freq_factors {
                theta /= factors[j];
            }
            if !theta.is_finite() {
                return Err(Error::Validation(format!(
                    "RoPE angle theta[{j}] is non-finite"
                )));
            }
            let (sin_t, cos_t) = theta.sin_cos();
            if !cos_t.is_finite() || !sin_t.is_finite() {
                return Err(Error::Validation(format!(
                    "RoPE trig output at pair {j} is non-finite"
                )));
            }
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

    fn validate_internal(&self) -> Result<()> {
        if self.delta_pos.abs() > MAX_ROPE_DELTA_POS {
            return Err(Error::Validation(format!(
                "RoPE table delta_pos {} exceeds exact FP64 bound",
                self.delta_pos
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(Error::Validation(format!(
                "RoPE table head_dim={} must be non-zero and even",
                self.head_dim
            )));
        }
        if !self.rope_dim.is_multiple_of(2) || self.rope_dim > self.head_dim {
            return Err(Error::Validation(format!(
                "RoPE table rope_dim={} invalid for head_dim={}",
                self.rope_dim, self.head_dim
            )));
        }
        let pairs = self.rope_dim / 2;
        if self.cos.len() != pairs || self.sin.len() != pairs {
            return Err(Error::Validation(format!(
                "RoPE table cos/sin lengths ({}/{}) != rope_dim/2 ({pairs})",
                self.cos.len(),
                self.sin.len()
            )));
        }
        if self.cos.iter().any(|v| !v.is_finite()) || self.sin.iter().any(|v| !v.is_finite()) {
            return Err(Error::Validation(
                "RoPE table contains non-finite cos/sin entry".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn pair_indices(&self, j: usize) -> (usize, usize) {
        match self.style {
            RopeStyle::Gemma4Proportional => (j, j + self.head_dim / 2),
            RopeStyle::NeoX => (j, j + self.rope_dim / 2),
            RopeStyle::Norm => (2 * j, 2 * j + 1),
        }
    }

    fn prevalidate_key(&self, key: &[f32]) -> Result<()> {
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
        let f32_max = f32::MAX as f64;
        for j in 0..self.cos.len() {
            let (i0, i1) = self.pair_indices(j);
            let x0 = key[i0] as f64;
            let x1 = key[i1] as f64;
            let c = self.cos[j];
            let s = self.sin[j];
            let y0 = x0 * c - x1 * s;
            let y1 = x0 * s + x1 * c;
            if !y0.is_finite() || y0.abs() > f32_max || !y1.is_finite() || y1.abs() > f32_max {
                return Err(Error::Validation(
                    "RoPE rebase produced out-of-range or non-finite FP32 value".into(),
                ));
            }
        }
        Ok(())
    }

    fn commit_key(&self, key: &mut [f32]) {
        if self.delta_pos == 0 || self.rope_dim == 0 {
            return;
        }
        for j in 0..self.cos.len() {
            let (i0, i1) = self.pair_indices(j);
            let x0 = key[i0] as f64;
            let x1 = key[i1] as f64;
            let c = self.cos[j];
            let s = self.sin[j];
            key[i0] = (x0 * c - x1 * s) as f32;
            key[i1] = (x0 * s + x1 * c) as f32;
        }
    }

    /// Apply rotation in-place atomically to one `head_dim`-wide key vector.
    ///
    /// Preserves all unrotated dimensions bit-for-bit. Fails closed with zero mutation on error.
    pub fn apply_in_place(&self, key: &mut [f32]) -> Result<()> {
        self.validate_internal()?;
        self.prevalidate_key(key)?;
        self.commit_key(key);
        Ok(())
    }

    /// Apply rotation in-place atomically across a contiguous `[n_tokens, n_kv_heads, head_dim]`
    /// key buffer. Fails closed with zero mutation if any element fails validation.
    pub fn apply_batch_in_place(&self, keys: &mut [f32]) -> Result<()> {
        self.validate_internal()?;
        if !keys.len().is_multiple_of(self.head_dim) {
            return Err(Error::Validation(format!(
                "keys len {} not divisible by head_dim {}",
                keys.len(),
                self.head_dim
            )));
        }
        if self.delta_pos == 0 || self.rope_dim == 0 {
            if keys.iter().any(|v| !v.is_finite()) {
                return Err(Error::Validation(
                    "RoPE rebase input contains non-finite FP32 value".into(),
                ));
            }
            return Ok(());
        }
        for chunk in keys.chunks_exact(self.head_dim) {
            self.prevalidate_key(chunk)?;
        }
        for chunk in keys.chunks_exact_mut(self.head_dim) {
            self.commit_key(chunk);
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
    if delta_pos == 0 || rope_dim == 0 {
        validate_rope_options(delta_pos, key.len(), rope_dim, rope_base, 1.0, None)?;
        if key.iter().any(|v| !v.is_finite()) {
            return Err(Error::Validation(
                "RoPE rebase input contains non-finite FP32 value".into(),
            ));
        }
        return Ok(key.to_vec());
    }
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

/// Rebase a contiguous `[n_tokens, n_kv_heads, head_dim]` FP32 key buffer **in place**
/// by `delta_pos`, enforcing fail-closed guards for post-RoPE K-norm and YaRN `ext_factor`.
///
/// When `delta_pos == 0` or `rope_dim == 0`, validates all parameters and finiteness with
/// zero heap allocation and zero trigonometric work. Fails closed with zero mutation on error.
#[allow(clippy::too_many_arguments)]
pub fn rebase_rope_keys_f32_in_place(
    keys: &mut [f32],
    head_dim: usize,
    delta_pos: i128,
    rope_dim: usize,
    rope_base: f64,
    style: RopeStyle,
    freq_scale: f64,
    freq_factors: Option<&[f64]>,
    has_k_norm_after_rope: bool,
    ext_factor: f64,
) -> Result<()> {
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
    if head_dim == 0 || !keys.len().is_multiple_of(head_dim) {
        return Err(Error::Validation(format!(
            "keys len {} not divisible by non-zero head_dim {head_dim}",
            keys.len()
        )));
    }
    if delta_pos == 0 || rope_dim == 0 {
        validate_rope_options(
            delta_pos,
            head_dim,
            rope_dim,
            rope_base,
            freq_scale,
            freq_factors,
        )?;
        if keys.iter().any(|v| !v.is_finite()) {
            return Err(Error::Validation(
                "RoPE rebase input contains non-finite FP32 value".into(),
            ));
        }
        return Ok(());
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
    table.apply_batch_in_place(keys)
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
    if head_dim == 0 || !keys.len().is_multiple_of(head_dim) {
        return Err(Error::Validation(format!(
            "keys len {} not divisible by non-zero head_dim {head_dim}",
            keys.len()
        )));
    }
    if delta_pos == 0 || rope_dim == 0 {
        validate_rope_options(
            delta_pos,
            head_dim,
            rope_dim,
            rope_base,
            freq_scale,
            freq_factors,
        )?;
        if keys.iter().any(|v| !v.is_finite()) {
            return Err(Error::Validation(
                "RoPE rebase input contains non-finite FP32 value".into(),
            ));
        }
        return Ok(keys.to_vec());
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
