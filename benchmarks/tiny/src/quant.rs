//! Per-row symmetric activation quantization.
//!
//! The rounding rule matches `tiny_core::math::quantize_row`: round half away
//! from zero by adding/subtracting `0.5` before truncating toward zero.

/// Quantize one activation row.
///
/// Returns `(quantized, sa)` where `sa = max_abs / 127`. Fully-zero rows use a
/// `1e-20` floor, matching the reference quantizer's degenerate-row behaviour.
pub fn quantize_row(src: &[f32]) -> (Vec<i8>, f32) {
    let mut big = 0.0_f32;
    for &v in src {
        let av = if v < 0.0 { -v } else { v };
        if av > big {
            big = av;
        }
    }
    if big < 1e-20 {
        big = 1e-20;
    }
    let k = 127.0_f32 / big;
    let mut dst = vec![0_i8; src.len()];
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        let q = v * k;
        *d = (if q < 0.0 { q - 0.5 } else { q + 0.5 }) as i8;
    }
    (dst, big / 127.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_half_away_from_zero() {
        let src = [1.0, -1.0, 0.5, -0.5, 0.0];
        let (q, s) = quantize_row(&src);
        assert_eq!(q, vec![127, -127, 64, -64, 0]);
        assert!((s - 1.0 / 127.0).abs() < 1e-12);
    }

    #[test]
    fn zero_row_uses_floor() {
        let (q, s) = quantize_row(&[0.0; 4]);
        assert_eq!(q, vec![0; 4]);
        assert!(s > 0.0);
    }
}
