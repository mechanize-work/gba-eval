//! Runtime-dispatched x86-64 AVX2 and AVX-512 audio kernels for `lockstep`.
//!
//! Every kernel here is `0 ULP` bit-exact against the scalar reference:
//! - For `i16` samples, `s * s <= 2^30`, so summing up to `2^22` squares in `u64`
//!   never exceeds `2^52 < 2^53` (exact integer range of IEEE-754 `f64`).
//! - Power spectrum (`re * re + im * im`) and Hann windowing (`s * w`) use
//!   separate non-FMA multiply and add instructions.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use rustfft::num_complex::Complex;

use crate::audio::LOGMEL_FFT_SIZE;

#[inline]
pub(crate) fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
}

#[inline]
pub(crate) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

// ─────────────────────────────────────────────────────────────────────────
// Exact `0 ULP` stereo-left RMS (integer u64 sum-of-squares)
// ─────────────────────────────────────────────────────────────────────────

/// Exact `0 ULP` RMS of left channel of interleaved stereo `i16` using AVX-512.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(crate) unsafe fn rms_stereo_left_avx512(buf: &[i16]) -> f64 {
    if buf.len() < 2 {
        return 0.0;
    }
    let n_left = buf.len().div_ceil(2);
    // Process full stereo pairs (`2 * pairs <= buf.len()`), stopping before any trailing lone i16.
    let n_pairs = buf.len() / 2;
    let ptr = buf.as_ptr() as *const u32;
    let mut total_f64 = 0.0f64;

    // Chunk size <= 2^22 pairs so each chunk's exact u64 sum <= 2^52 < 2^53 (exact in f64).
    const CHUNK_PAIRS: usize = 1 << 20;
    let mut off = 0usize;
    while off < n_pairs {
        let end = (off + CHUNK_PAIRS).min(n_pairs);
        let mut acc = _mm512_setzero_si512();
        let mut i = off;
        while i + 16 <= end {
            let v = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
            let left_i32 = _mm512_srai_epi32::<16>(_mm512_slli_epi32::<16>(v));
            let abs_u32 = _mm512_abs_epi32(left_i32);
            let sq_even = _mm512_mul_epu32(abs_u32, abs_u32);
            let hi = _mm512_srli_epi64::<32>(abs_u32);
            let sq_odd = _mm512_mul_epu32(hi, hi);
            acc = _mm512_add_epi64(acc, _mm512_add_epi64(sq_even, sq_odd));
            i += 16;
        }
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
        let mut chunk_sum: u64 = lanes.iter().sum();
        while i < end {
            let s = buf[2 * i] as i64;
            chunk_sum += (s * s) as u64;
            i += 1;
        }
        total_f64 += chunk_sum as f64;
        off = end;
    }
    if buf.len() % 2 == 1 {
        let s = buf[buf.len() - 1] as f64;
        total_f64 += s * s;
    }
    (total_f64 / n_left as f64).sqrt()
}

/// Exact `0 ULP` RMS of left channel of interleaved stereo `i16` using AVX2.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rms_stereo_left_avx2(buf: &[i16]) -> f64 {
    if buf.len() < 2 {
        return 0.0;
    }
    let n_left = buf.len().div_ceil(2);
    let n_pairs = buf.len() / 2;
    let ptr = buf.as_ptr() as *const u32;
    let mut total_f64 = 0.0f64;

    const CHUNK_PAIRS: usize = 1 << 20;
    let mut off = 0usize;
    while off < n_pairs {
        let end = (off + CHUNK_PAIRS).min(n_pairs);
        let mut acc = _mm256_setzero_si256();
        let mut i = off;
        while i + 8 <= end {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let left_i32 = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
            let abs_u32 = _mm256_abs_epi32(left_i32);
            let sq_even = _mm256_mul_epu32(abs_u32, abs_u32);
            let hi = _mm256_srli_epi64::<32>(abs_u32);
            let sq_odd = _mm256_mul_epu32(hi, hi);
            acc = _mm256_add_epi64(acc, _mm256_add_epi64(sq_even, sq_odd));
            i += 8;
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        let mut chunk_sum: u64 = lanes.iter().sum();
        while i < end {
            let s = buf[2 * i] as i64;
            chunk_sum += (s * s) as u64;
            i += 1;
        }
        total_f64 += chunk_sum as f64;
        off = end;
    }
    if buf.len() % 2 == 1 {
        let s = buf[buf.len() - 1] as f64;
        total_f64 += s * s;
    }
    (total_f64 / n_left as f64).sqrt()
}

// ─────────────────────────────────────────────────────────────────────────
// Exact `0 ULP` fused stereo-left RMS + Hann windowing into `Complex<f64>`
// ─────────────────────────────────────────────────────────────────────────

/// Fused AVX-512 stereo-left `i16 -> f64` RMS + Hann windowing for one 1024-sample frame (`0 ULP`).
///
/// # Safety
/// Caller must guarantee `2 * (start + LOGMEL_FFT_SIZE - 1) < stereo_i16.len()`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(crate) unsafe fn rms_and_window_avx512(
    stereo_i16: &[i16],
    start: usize,
    window: &[f64; LOGMEL_FFT_SIZE],
    fft_buf: &mut [Complex<f64>; LOGMEL_FFT_SIZE],
) -> f64 {
    let win = LOGMEL_FFT_SIZE;
    // If the final left sample is a lone odd trailing element (`2*(start+1024) > len`),
    // stop SIMD 16 samples early so no 32-bit stereo load ever reads past `stereo_i16.len()`.
    let simd_limit = if 2 * (start + win) <= stereo_i16.len() {
        win
    } else {
        win - 16
    };

    let src = stereo_i16.as_ptr().add(2 * start) as *const u32;
    let wp = window.as_ptr();
    let dst = fft_buf.as_mut_ptr() as *mut f64;

    let zero = _mm512_setzero_pd();
    // Interleave [v0, 0, v1, 0, v2, 0, v3, 0] and [v4, 0, v5, 0, v6, 0, v7, 0]
    let idx_lo = _mm512_set_epi64(8, 3, 8, 2, 8, 1, 8, 0);
    let idx_hi = _mm512_set_epi64(8, 7, 8, 6, 8, 5, 8, 4);

    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i < simd_limit {
        let v = _mm512_loadu_si512(src.add(i) as *const __m512i);
        let left_i32 = _mm512_srai_epi32::<16>(_mm512_slli_epi32::<16>(v));
        let abs_u32 = _mm512_abs_epi32(left_i32);
        let sq_even = _mm512_mul_epu32(abs_u32, abs_u32);
        let hi = _mm512_srli_epi64::<32>(abs_u32);
        let sq_odd = _mm512_mul_epu32(hi, hi);
        acc = _mm512_add_epi64(acc, _mm512_add_epi64(sq_even, sq_odd));

        let f_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(left_i32));
        let f_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(left_i32));
        let m_lo = _mm512_mul_pd(f_lo, _mm512_loadu_pd(wp.add(i)));
        let m_hi = _mm512_mul_pd(f_hi, _mm512_loadu_pd(wp.add(i + 8)));

        _mm512_storeu_pd(dst.add(2 * i), _mm512_permutex2var_pd(m_lo, idx_lo, zero));
        _mm512_storeu_pd(dst.add(2 * i + 8), _mm512_permutex2var_pd(m_lo, idx_hi, zero));
        _mm512_storeu_pd(dst.add(2 * i + 16), _mm512_permutex2var_pd(m_hi, idx_lo, zero));
        _mm512_storeu_pd(dst.add(2 * i + 24), _mm512_permutex2var_pd(m_hi, idx_hi, zero));
        i += 16;
    }

    let mut lanes = [0u64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    let mut sum_sq: u64 = lanes.iter().sum();

    while i < win {
        let s_i = stereo_i16[2 * (start + i)] as i64;
        sum_sq += (s_i * s_i) as u64;
        fft_buf[i] = Complex { re: (s_i as f64) * window[i], im: 0.0 };
        i += 1;
    }
    ((sum_sq as f64) / win as f64).sqrt()
}

/// Fused AVX2 stereo-left `i16 -> f64` RMS + Hann windowing for one 1024-sample frame (`0 ULP`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rms_and_window_avx2(
    stereo_i16: &[i16],
    start: usize,
    window: &[f64; LOGMEL_FFT_SIZE],
    fft_buf: &mut [Complex<f64>; LOGMEL_FFT_SIZE],
) -> f64 {
    let win = LOGMEL_FFT_SIZE;
    let simd_limit = if 2 * (start + win) <= stereo_i16.len() {
        win
    } else {
        win - 8
    };

    let src = stereo_i16.as_ptr().add(2 * start) as *const u32;
    let wp = window.as_ptr();
    let dst = fft_buf.as_mut_ptr() as *mut f64;
    let zero = _mm256_setzero_pd();

    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i < simd_limit {
        let v = _mm256_loadu_si256(src.add(i) as *const __m256i);
        let left_i32 = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
        let abs_u32 = _mm256_abs_epi32(left_i32);
        let sq_even = _mm256_mul_epu32(abs_u32, abs_u32);
        let hi = _mm256_srli_epi64::<32>(abs_u32);
        let sq_odd = _mm256_mul_epu32(hi, hi);
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(sq_even, sq_odd));

        let f_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(left_i32));
        let f_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(left_i32));
        let m_lo = _mm256_mul_pd(f_lo, _mm256_loadu_pd(wp.add(i)));
        let m_hi = _mm256_mul_pd(f_hi, _mm256_loadu_pd(wp.add(i + 4)));

        let u0 = _mm256_unpacklo_pd(m_lo, zero);
        let u1 = _mm256_unpackhi_pd(m_lo, zero);
        _mm256_storeu_pd(dst.add(2 * i), _mm256_permute2f128_pd::<0x20>(u0, u1));
        _mm256_storeu_pd(dst.add(2 * i + 4), _mm256_permute2f128_pd::<0x31>(u0, u1));

        let u2 = _mm256_unpacklo_pd(m_hi, zero);
        let u3 = _mm256_unpackhi_pd(m_hi, zero);
        _mm256_storeu_pd(dst.add(2 * i + 8), _mm256_permute2f128_pd::<0x20>(u2, u3));
        _mm256_storeu_pd(dst.add(2 * i + 12), _mm256_permute2f128_pd::<0x31>(u2, u3));
        i += 8;
    }

    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum_sq: u64 = lanes.iter().sum();

    while i < win {
        let s_i = stereo_i16[2 * (start + i)] as i64;
        sum_sq += (s_i * s_i) as u64;
        fft_buf[i] = Complex { re: (s_i as f64) * window[i], im: 0.0 };
        i += 1;
    }
    ((sum_sq as f64) / win as f64).sqrt()
}

// ─────────────────────────────────────────────────────────────────────────
// Exact `0 ULP` AVX-512 / AVX2 power spectrum (`re*re + im*im`, non-FMA)
// ─────────────────────────────────────────────────────────────────────────

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(crate) unsafe fn power_spectrum_avx512(
    fft_buf: &[Complex<f64>; LOGMEL_FFT_SIZE],
    n_power: usize,
    power: &mut [f64; LOGMEL_FFT_SIZE / 2 + 1],
) {
    let src = fft_buf.as_ptr() as *const f64;
    let dst = power.as_mut_ptr();
    let idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);

    let mut k = 0usize;
    while k + 8 <= n_power {
        let v0 = _mm512_loadu_pd(src.add(2 * k));
        let v1 = _mm512_loadu_pd(src.add(2 * k + 8));
        let re = _mm512_permutex2var_pd(v0, idx_re, v1);
        let im = _mm512_permutex2var_pd(v0, idx_im, v1);
        let p = _mm512_add_pd(_mm512_mul_pd(re, re), _mm512_mul_pd(im, im));
        _mm512_storeu_pd(dst.add(k), p);
        k += 8;
    }
    while k < n_power {
        power[k] = fft_buf[k].norm_sqr();
        k += 1;
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn power_spectrum_avx2(
    fft_buf: &[Complex<f64>; LOGMEL_FFT_SIZE],
    n_power: usize,
    power: &mut [f64; LOGMEL_FFT_SIZE / 2 + 1],
) {
    let src = fft_buf.as_ptr() as *const f64;
    let dst = power.as_mut_ptr();

    let mut k = 0usize;
    while k + 4 <= n_power {
        let v0 = _mm256_loadu_pd(src.add(2 * k)); // [re0, im0, re1, im1]
        let v1 = _mm256_loadu_pd(src.add(2 * k + 4)); // [re2, im2, re3, im3]
        let s0 = _mm256_mul_pd(v0, v0);
        let s1 = _mm256_mul_pd(v1, v1);
        // hadd_pd(s0, s1) -> [re0^2+im0^2, re2^2+im2^2, re1^2+im1^2, re3^2+im3^2]
        let h = _mm256_hadd_pd(s0, s1);
        // Permute [0, 2, 1, 3] = 0b11_01_10_00 = 0xD8
        let p = _mm256_permute4x64_pd::<0xD8>(h);
        _mm256_storeu_pd(dst.add(k), p);
        k += 4;
    }
    while k < n_power {
        power[k] = fft_buf[k].norm_sqr();
        k += 1;
    }
}
