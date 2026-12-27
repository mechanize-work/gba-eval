//! Runtime-dispatched x86-64 AVX2 and AVX-512 video kernels for `lockstep`.
//!
//! Every function here preserves exact IEEE-754 binary32 operation order (`0 ULP`
//! bit-exact against the scalar reference — no FMA contraction and no floating-point
//! reassociation).

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use crate::video::{
    FrameCompareResult, GMSD_T, LUMA_B, LUMA_G, LUMA_R, SSIM_FLOORED_PERCEPTUAL_FLOOR,
};
use crate::{FLAT_FRAME_THRESHOLD, GBA_H, GBA_PIXELS, GBA_W};

const SSIM_BLOCK: usize = 10;
const SSIM_BLOCKS_X: usize = GBA_W / SSIM_BLOCK; // 24
const SSIM_BLOCKS_Y: usize = GBA_H / SSIM_BLOCK; // 16

#[inline]
pub(crate) fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
}

#[inline]
pub(crate) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

// ─────────────────────────────────────────────────────────────────────────
// Shared 8×10 block-row transpose helpers (exact 0-ULP column order)
// ─────────────────────────────────────────────────────────────────────────

/// Transpose the first 8 columns (`dx = 0..8`) of 8 contiguous 10-pixel blocks
/// starting at `base`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_stride10_avx2(base: *const f32) -> [__m256; 8] {
    let r0 = _mm256_loadu_ps(base);
    let r1 = _mm256_loadu_ps(base.add(10));
    let r2 = _mm256_loadu_ps(base.add(20));
    let r3 = _mm256_loadu_ps(base.add(30));
    let r4 = _mm256_loadu_ps(base.add(40));
    let r5 = _mm256_loadu_ps(base.add(50));
    let r6 = _mm256_loadu_ps(base.add(60));
    let r7 = _mm256_loadu_ps(base.add(70));

    let t0 = _mm256_unpacklo_ps(r0, r1);
    let t1 = _mm256_unpackhi_ps(r0, r1);
    let t2 = _mm256_unpacklo_ps(r2, r3);
    let t3 = _mm256_unpackhi_ps(r2, r3);
    let t4 = _mm256_unpacklo_ps(r4, r5);
    let t5 = _mm256_unpackhi_ps(r4, r5);
    let t6 = _mm256_unpacklo_ps(r6, r7);
    let t7 = _mm256_unpackhi_ps(r6, r7);

    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    [
        _mm256_permute2f128_ps::<0x20>(s0, s4),
        _mm256_permute2f128_ps::<0x20>(s1, s5),
        _mm256_permute2f128_ps::<0x20>(s2, s6),
        _mm256_permute2f128_ps::<0x20>(s3, s7),
        _mm256_permute2f128_ps::<0x31>(s0, s4),
        _mm256_permute2f128_ps::<0x31>(s1, s5),
        _mm256_permute2f128_ps::<0x31>(s2, s6),
        _mm256_permute2f128_ps::<0x31>(s3, s7),
    ]
}

/// Transpose the last 2 columns (`dx = 8, 9`) of 8 contiguous 10-pixel blocks
/// starting at `base`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x2_stride10_avx2(base: *const f32) -> (__m256, __m256) {
    let lo01 = _mm_castpd_ps(_mm_set_pd(
        core::ptr::read_unaligned(base.add(18) as *const f64),
        core::ptr::read_unaligned(base.add(8) as *const f64),
    ));
    let lo23 = _mm_castpd_ps(_mm_set_pd(
        core::ptr::read_unaligned(base.add(38) as *const f64),
        core::ptr::read_unaligned(base.add(28) as *const f64),
    ));
    let hi45 = _mm_castpd_ps(_mm_set_pd(
        core::ptr::read_unaligned(base.add(58) as *const f64),
        core::ptr::read_unaligned(base.add(48) as *const f64),
    ));
    let hi67 = _mm_castpd_ps(_mm_set_pd(
        core::ptr::read_unaligned(base.add(78) as *const f64),
        core::ptr::read_unaligned(base.add(68) as *const f64),
    ));
    let v0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo01), hi45);
    let v1 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo23), hi67);
    (_mm256_shuffle_ps::<0x88>(v0, v1), _mm256_shuffle_ps::<0xDD>(v0, v1))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn finalize_ssim_8_avx2(
    s_r: __m256,
    s_c: __m256,
    ss_r: __m256,
    ss_c: __m256,
    sxy: __m256,
    c1: __m256,
    c2: __m256,
) -> [f32; 8] {
    let n = _mm256_set1_ps(100.0);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);

    let mu_r = _mm256_div_ps(s_r, n);
    let mu_c = _mm256_div_ps(s_c, n);
    let mu_r2 = _mm256_mul_ps(mu_r, mu_r);
    let mu_c2 = _mm256_mul_ps(mu_c, mu_c);
    let mu_rc = _mm256_mul_ps(mu_r, mu_c);

    let var_r = _mm256_max_ps(_mm256_sub_ps(_mm256_div_ps(ss_r, n), mu_r2), zero);
    let var_c = _mm256_max_ps(_mm256_sub_ps(_mm256_div_ps(ss_c, n), mu_c2), zero);
    let cov = _mm256_sub_ps(_mm256_div_ps(sxy, n), mu_rc);

    let l_num = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, mu_r), mu_c), c1);
    let l_den = _mm256_add_ps(_mm256_add_ps(mu_r2, mu_c2), c1);
    let l = _mm256_div_ps(l_num, l_den);

    let cs_num = _mm256_add_ps(_mm256_mul_ps(two, cov), c2);
    let cs_den = _mm256_add_ps(_mm256_add_ps(var_r, var_c), c2);
    let cs = _mm256_div_ps(cs_num, cs_den);

    let block_ssim = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(l, cs), zero), one);
    let block_defect = _mm256_sub_ps(one, block_ssim);

    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), block_defect);
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn finalize_ssim_16_avx512(
    s_r: __m512,
    s_c: __m512,
    ss_r: __m512,
    ss_c: __m512,
    sxy: __m512,
    c1: __m512,
    c2: __m512,
) -> [f32; 16] {
    let n = _mm512_set1_ps(100.0);
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let two = _mm512_set1_ps(2.0);

    let mu_r = _mm512_div_ps(s_r, n);
    let mu_c = _mm512_div_ps(s_c, n);
    let mu_r2 = _mm512_mul_ps(mu_r, mu_r);
    let mu_c2 = _mm512_mul_ps(mu_c, mu_c);
    let mu_rc = _mm512_mul_ps(mu_r, mu_c);

    let var_r = _mm512_max_ps(_mm512_sub_ps(_mm512_div_ps(ss_r, n), mu_r2), zero);
    let var_c = _mm512_max_ps(_mm512_sub_ps(_mm512_div_ps(ss_c, n), mu_c2), zero);
    let cov = _mm512_sub_ps(_mm512_div_ps(sxy, n), mu_rc);

    let l_num = _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(two, mu_r), mu_c), c1);
    let l_den = _mm512_add_ps(_mm512_add_ps(mu_r2, mu_c2), c1);
    let l = _mm512_div_ps(l_num, l_den);

    let cs_num = _mm512_add_ps(_mm512_mul_ps(two, cov), c2);
    let cs_den = _mm512_add_ps(_mm512_add_ps(var_r, var_c), c2);
    let cs = _mm512_div_ps(cs_num, cs_den);

    let block_ssim = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(l, cs), zero), one);
    let block_defect = _mm512_sub_ps(one, block_ssim);

    let mut out = [0.0f32; 16];
    _mm512_storeu_ps(out.as_mut_ptr(), block_defect);
    out
}

#[inline(always)]
fn accumulate_defects_24(sum_defect: &mut f32, d0: &[f32], d1: &[f32]) {
    for &d in d0 {
        if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
            *sum_defect += d;
        }
    }
    for &d in d1 {
        if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
            *sum_defect += d;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────
// AVX2 kernels (`0 ULP` bit-exact)
// ─────────────────────────────────────────────────────────────────────────

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn luma_8_avx2(px: __m256i) -> __m256 {
    let m_hi = _mm256_set1_epi32(0x00F8_F8F8u32 as i32);
    let m_lo = _mm256_set1_epi32(0x0007_0707u32 as i32);
    let m_ff = _mm256_set1_epi32(0xFF);
    let cr = _mm256_set1_ps(0.299);
    let cg = _mm256_set1_ps(0.587);
    let cb = _mm256_set1_ps(0.114);

    let exp = _mm256_or_si256(
        _mm256_and_si256(px, m_hi),
        _mm256_and_si256(_mm256_srli_epi32::<5>(px), m_lo),
    );
    let r = _mm256_cvtepi32_ps(_mm256_and_si256(exp, m_ff));
    let g = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<8>(exp), m_ff));
    let b = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(exp));
    _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(cr, r), _mm256_mul_ps(cg, g)),
        _mm256_mul_ps(cb, b),
    )
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn fill_luma_row_avx2(src: &[u32; GBA_W], dst: &mut [f32; GBA_W]) {
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < GBA_W {
        let p0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
        let p1 = _mm256_loadu_si256(sp.add(i + 8) as *const __m256i);
        _mm256_storeu_ps(dp.add(i), luma_8_avx2(p0));
        _mm256_storeu_ps(dp.add(i + 8), luma_8_avx2(p1));
        i += 16;
    }
}

/// Accumulate 8 blocks from one row in AVX2 (`0 ULP`), keeping register pressure minimal.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ssim_accum_group8_avx2(
    r_base: *const f32,
    c_base: *const f32,
    sr: &mut __m256,
    sc: &mut __m256,
    ssr: &mut __m256,
    ssc: &mut __m256,
    sxy: &mut __m256,
) {
    let rc8 = transpose_8x8_stride10_avx2(r_base);
    let cc8 = transpose_8x8_stride10_avx2(c_base);
    let (mut vr, mut vc, mut vrr, mut vcc, mut vrc) = (*sr, *sc, *ssr, *ssc, *sxy);
    for dx in 0..8 {
        let rv = rc8[dx];
        let cv = cc8[dx];
        vr = _mm256_add_ps(vr, rv);
        vc = _mm256_add_ps(vc, cv);
        vrr = _mm256_add_ps(vrr, _mm256_mul_ps(rv, rv));
        vcc = _mm256_add_ps(vcc, _mm256_mul_ps(cv, cv));
        vrc = _mm256_add_ps(vrc, _mm256_mul_ps(rv, cv));
    }
    let (r8, r9) = transpose_8x2_stride10_avx2(r_base);
    let (c8, c9) = transpose_8x2_stride10_avx2(c_base);
    for (rv, cv) in [(r8, c8), (r9, c9)] {
        vr = _mm256_add_ps(vr, rv);
        vc = _mm256_add_ps(vc, cv);
        vrr = _mm256_add_ps(vrr, _mm256_mul_ps(rv, rv));
        vcc = _mm256_add_ps(vcc, _mm256_mul_ps(cv, cv));
        vrc = _mm256_add_ps(vrc, _mm256_mul_ps(rv, cv));
    }
    *sr = vr;
    *sc = vc;
    *ssr = vrr;
    *ssc = vcc;
    *sxy = vrc;
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ssim_floored_avx2(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let c1 = _mm256_set1_ps((0.01 * 255.0f32).powi(2));
    let c2 = _mm256_set1_ps((0.03 * 255.0f32).powi(2));
    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;
    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut sum_defect = 0.0f32;

    for by in 0..SSIM_BLOCKS_Y {
        let z = _mm256_setzero_ps();
        let (mut sr, mut sc, mut ssr, mut ssc, mut sxy) = ([z; 3], [z; 3], [z; 3], [z; 3], [z; 3]);
        let y0 = by * SSIM_BLOCK;
        for dy in 0..SSIM_BLOCK {
            let off = (y0 + dy) * GBA_W;
            let r_src: &[u32; GBA_W] = &*(ref_fb.as_ptr().add(off) as *const [u32; GBA_W]);
            let c_src: &[u32; GBA_W] = &*(cand_fb.as_ptr().add(off) as *const [u32; GBA_W]);
            fill_luma_row_avx2(r_src, &mut r_row);
            fill_luma_row_avx2(c_src, &mut c_row);
            for g in 0..3 {
                ssim_accum_group8_avx2(
                    r_row.as_ptr().add(g * 80),
                    c_row.as_ptr().add(g * 80),
                    &mut sr[g], &mut sc[g], &mut ssr[g], &mut ssc[g], &mut sxy[g],
                );
            }
        }
        for g in 0..3 {
            let defs = finalize_ssim_8_avx2(sr[g], sc[g], ssr[g], ssc[g], sxy[g], c1, c2);
            for d in defs {
                if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
                    sum_defect += d;
                }
            }
        }
    }
    (sum_defect / n_total).clamp(0.0, 1.0)
}

const fn make_compress8_idx() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut out = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m & (1 << lane)) != 0 {
                table[m][out] = lane as u8;
                out += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
}

/// 2 KiB L1d-resident branchless lane-compaction table for AVX2 `vpermps`/`vpermd`.
const COMPRESS8_IDX: [[u8; 8]; 256] = make_compress8_idx();

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn luma_mae_avx2(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let qmask = _mm256_set1_epi32(0x00F8_F8F8u32 as i32);
    let zero = _mm256_setzero_si256();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let rp = ref_fb.as_ptr();
    let cp = cand_fb.as_ptr();
    let mut acc = 0.0f32;
    let mut r_buf = [0u32; GBA_W + 8];
    let mut c_buf = [0u32; GBA_W + 8];
    let mut d_buf = [0.0f32; GBA_W + 8];

    // Branchless register-to-register stream compaction via 2 KiB L1d LUT + vpermd:
    // skips quant5-identical pixels without branch mispredicts while preserving exact
    // left-to-right serial f32 accumulation order (0 ULP).
    for y in 0..GBA_H {
        let base = y * GBA_W;
        let mut n = 0usize;
        let mut x = 0usize;
        while x < GBA_W {
            let rpx = _mm256_loadu_si256(rp.add(base + x) as *const __m256i);
            let cpx = _mm256_loadu_si256(cp.add(base + x) as *const __m256i);
            let xq = _mm256_and_si256(_mm256_xor_si256(rpx, cpx), qmask);
            let eq = _mm256_cmpeq_epi32(xq, zero);
            let nz = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFF;
            let perm = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                COMPRESS8_IDX[nz as usize].as_ptr() as *const __m128i,
            ));
            let rc = _mm256_permutevar8x32_epi32(rpx, perm);
            let cc = _mm256_permutevar8x32_epi32(cpx, perm);
            _mm256_storeu_si256(r_buf.as_mut_ptr().add(n) as *mut __m256i, rc);
            _mm256_storeu_si256(c_buf.as_mut_ptr().add(n) as *mut __m256i, cc);
            n += nz.count_ones() as usize;
            x += 8;
        }
        let mut j = 0usize;
        while j < n {
            let rpx = _mm256_loadu_si256(r_buf.as_ptr().add(j) as *const __m256i);
            let cpx = _mm256_loadu_si256(c_buf.as_ptr().add(j) as *const __m256i);
            let d = _mm256_and_ps(_mm256_sub_ps(luma_8_avx2(rpx), luma_8_avx2(cpx)), abs_mask);
            _mm256_storeu_ps(d_buf.as_mut_ptr().add(j), d);
            j += 8;
        }
        for &v in &d_buf[..n] {
            acc += v;
        }
    }
    acc / GBA_PIXELS as f32
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn prewitt_row_avx2(
    prev: &[f32; GBA_W],
    curr: &[f32; GBA_W],
    next: &[f32; GBA_W],
    out: &mut [f32; GBA_W],
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn prewitt_px(
        p00: f32, p01: f32, p02: f32,
        p10: f32, p12: f32,
        p20: f32, p21: f32, p22: f32,
    ) -> f32 {
        let gx = (p02 - p00 + p12 - p10 + p22 - p20) / 3.0;
        let gy = (p20 - p00 + p21 - p01 + p22 - p02) / 3.0;
        (gx * gx + gy * gy).sqrt()
    }

    out[0] = prewitt_px(
        prev[0], prev[0], prev[1],
        curr[0], curr[1],
        next[0], next[0], next[1],
    );

    let three = _mm256_set1_ps(3.0);
    let pp = prev.as_ptr();
    let cp = curr.as_ptr();
    let np = next.as_ptr();
    let op = out.as_mut_ptr();
    let mut x = 1usize;
    while x <= GBA_W - 9 {
        let p00 = _mm256_loadu_ps(pp.add(x - 1));
        let p01 = _mm256_loadu_ps(pp.add(x));
        let p02 = _mm256_loadu_ps(pp.add(x + 1));
        let p10 = _mm256_loadu_ps(cp.add(x - 1));
        let p12 = _mm256_loadu_ps(cp.add(x + 1));
        let p20 = _mm256_loadu_ps(np.add(x - 1));
        let p21 = _mm256_loadu_ps(np.add(x));
        let p22 = _mm256_loadu_ps(np.add(x + 1));

        let gx = _mm256_div_ps(
            _mm256_sub_ps(
                _mm256_add_ps(
                    _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(p02, p00), p12), p10),
                    p22,
                ),
                p20,
            ),
            three,
        );
        let gy = _mm256_div_ps(
            _mm256_sub_ps(
                _mm256_add_ps(
                    _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(p20, p00), p21), p01),
                    p22,
                ),
                p02,
            ),
            three,
        );
        let mag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy)));
        _mm256_storeu_ps(op.add(x), mag);
        x += 8;
    }
    while x < GBA_W - 1 {
        out[x] = prewitt_px(
            prev[x - 1], prev[x], prev[x + 1],
            curr[x - 1], curr[x + 1],
            next[x - 1], next[x], next[x + 1],
        );
        x += 1;
    }
    let last = GBA_W - 1;
    out[last] = prewitt_px(
        prev[last - 1], prev[last], prev[last],
        curr[last - 1], curr[last],
        next[last - 1], next[last], next[last],
    );
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gmsd_avx2(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let mut r_rows = [[0.0f32; GBA_W]; 3];
    let mut c_rows = [[0.0f32; GBA_W]; 3];
    let mut gr_row = [0.0f32; GBA_W];
    let mut gc_row = [0.0f32; GBA_W];
    let mut gms_row = [0.0f32; GBA_W];

    let row_ptr = |fb: &[u32; GBA_PIXELS], y: usize| -> &[u32; GBA_W] {
        &*(fb.as_ptr().add(y * GBA_W) as *const [u32; GBA_W])
    };

    fill_luma_row_avx2(row_ptr(ref_fb, 0), &mut r_rows[0]);
    fill_luma_row_avx2(row_ptr(cand_fb, 0), &mut c_rows[0]);
    fill_luma_row_avx2(row_ptr(ref_fb, 1), &mut r_rows[1]);
    fill_luma_row_avx2(row_ptr(cand_fb, 1), &mut c_rows[1]);

    let mut gms = Vec::with_capacity(GBA_PIXELS);
    let mut mean = 0.0f32;
    let two = _mm256_set1_ps(2.0);
    let tv = _mm256_set1_ps(GMSD_T);

    for y in 0..GBA_H {
        let (prev_i, curr_i, next_i) = if y == 0 {
            (0, 0, 1)
        } else if y + 1 < GBA_H {
            let next_slot = (y + 1) % 3;
            fill_luma_row_avx2(row_ptr(ref_fb, y + 1), &mut r_rows[next_slot]);
            fill_luma_row_avx2(row_ptr(cand_fb, y + 1), &mut c_rows[next_slot]);
            ((y - 1) % 3, y % 3, next_slot)
        } else {
            ((y - 1) % 3, y % 3, y % 3)
        };

        prewitt_row_avx2(&r_rows[prev_i], &r_rows[curr_i], &r_rows[next_i], &mut gr_row);
        prewitt_row_avx2(&c_rows[prev_i], &c_rows[curr_i], &c_rows[next_i], &mut gc_row);

        let grp = gr_row.as_ptr();
        let gcp = gc_row.as_ptr();
        let outp = gms_row.as_mut_ptr();
        let mut x = 0usize;
        while x < GBA_W {
            let gr = _mm256_loadu_ps(grp.add(x));
            let gc = _mm256_loadu_ps(gcp.add(x));
            let num = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, gr), gc), tv);
            let den = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(gr, gr), _mm256_mul_ps(gc, gc)),
                tv,
            );
            _mm256_storeu_ps(outp.add(x), _mm256_div_ps(num, den));
            x += 8;
        }
        for &v in &gms_row {
            mean += v;
        }
        gms.extend_from_slice(&gms_row);
    }

    let n = GBA_PIXELS as f32;
    mean /= n;
    let mut var = 0.0f32;
    for &v in &gms {
        let d = v - mean;
        var += d * d;
    }
    (var / n).sqrt()
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ref_in_motion_avx2(
    prev: &[u32; GBA_PIXELS],
    curr: &[u32; GBA_PIXELS],
) -> bool {
    let qmask = _mm256_set1_epi32(0x00F8_F8F8u32 as i32);
    let pp = prev.as_ptr();
    let cp = curr.as_ptr();
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let a = _mm256_loadu_si256(pp.add(i) as *const __m256i);
        let b = _mm256_loadu_si256(cp.add(i) as *const __m256i);
        let diff = _mm256_and_si256(_mm256_xor_si256(a, b), qmask);
        if _mm256_testz_si256(diff, diff) == 0 {
            return true;
        }
        i += 8;
    }
    false
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn diff_frame_avx2(
    a: &[u32; GBA_PIXELS],
    b: &[u32; GBA_PIXELS],
) -> usize {
    let qmask = _mm256_set1_epi32(0x00F8_F8F8u32 as i32);
    let zero = _mm256_setzero_si256();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut diff_count = 0usize;
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        let xq = _mm256_and_si256(_mm256_xor_si256(va, vb), qmask);
        let eq = _mm256_cmpeq_epi32(xq, zero);
        let m = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFF;
        diff_count += m.count_ones() as usize;
        i += 8;
    }
    diff_count
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn is_flat_frame_avx2(fb: &[u32; GBA_PIXELS]) -> bool {
    let first = _mm256_set1_epi32(fb[0] as i32);
    let p = fb.as_ptr();
    let mut matching = 0usize;
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let v = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let eq = _mm256_cmpeq_epi32(v, first);
        matching += (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32).count_ones() as usize;
        i += 8;
    }
    matching as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD
}

/// Fused AVX2 frame comparison storing `prev_ref_luma` in transposed block-column layout
/// (`[by:16][dy:10][g:3][dx:10][lane:8]` = 38,400 `f32`) so `prev_ref` needs ZERO transpose!
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn compare_frame_fused_avx2(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
    prev_ref_fb: &mut [u32; GBA_PIXELS],
    prev_ref_luma: &mut [f32; GBA_PIXELS],
    frame: u32,
) -> FrameCompareResult {
    let in_motion = frame == 0 || ref_in_motion_avx2(prev_ref_fb, ref_fb);
    let compute_ref_ssim = frame > 0 && in_motion;
    let update_prev = frame == 0 || in_motion;

    let c1 = _mm256_set1_ps((0.01 * 255.0f32).powi(2));
    let c2 = _mm256_set1_ps((0.03 * 255.0f32).powi(2));
    let qmask = _mm256_set1_epi32(0x00F8_F8F8u32 as i32);
    let zero = _mm256_setzero_si256();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let cand0 = _mm256_set1_epi32(cand_fb[0] as i32);
    let ref0 = _mm256_set1_epi32(ref_fb[0] as i32);

    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut d_buf = [0.0f32; GBA_W + 8];
    let mut sum_defect_rc = 0.0f32;
    let mut sum_defect_rr = 0.0f32;
    let mut mae_acc = 0.0f32;
    let mut raw_diff = 0usize;
    let mut cand_match = 0usize;
    let mut ref_match = 0usize;

    for by in 0..SSIM_BLOCKS_Y {
        let z = _mm256_setzero_ps();
        let (mut rc_sr, mut rc_sc, mut rc_ssr, mut rc_ssc, mut rc_sxy) = ([z; 3], [z; 3], [z; 3], [z; 3], [z; 3]);
        let (mut rr_sr, mut rr_sc, mut rr_ssr, mut rr_ssc, mut rr_sxy) = ([z; 3], [z; 3], [z; 3], [z; 3], [z; 3]);
        let y0 = by * SSIM_BLOCK;

        for dy in 0..SSIM_BLOCK {
            let row_off = (y0 + dy) * GBA_W;
            let rp = ref_fb.as_ptr().add(row_off);
            let cp = cand_fb.as_ptr().add(row_off);
            let prev_fb_ptr = prev_ref_fb.as_mut_ptr().add(row_off);
            let dr = r_row.as_mut_ptr();
            let dc = c_row.as_mut_ptr();
            let dd = d_buf.as_mut_ptr();
            let mut row_diff_count = 0usize;

            let mut x = 0usize;
            while x < GBA_W {
                let rpx = _mm256_loadu_si256(rp.add(x) as *const __m256i);
                let cpx = _mm256_loadu_si256(cp.add(x) as *const __m256i);
                if update_prev {
                    _mm256_storeu_si256(prev_fb_ptr.add(x) as *mut __m256i, rpx);
                }

                let cm = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(cpx, cand0))) as u32;
                let rm = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(rpx, ref0))) as u32;
                cand_match += cm.count_ones() as usize;
                ref_match += rm.count_ones() as usize;

                let xq = _mm256_and_si256(_mm256_xor_si256(rpx, cpx), qmask);
                let eq = _mm256_cmpeq_epi32(xq, zero);
                let nz = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFF;

                let rl = luma_8_avx2(rpx);
                let cl = luma_8_avx2(cpx);
                _mm256_storeu_ps(dr.add(x), rl);
                _mm256_storeu_ps(dc.add(x), cl);
                let d = _mm256_and_ps(_mm256_sub_ps(rl, cl), abs_mask);
                let perm = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    COMPRESS8_IDX[nz as usize].as_ptr() as *const __m128i,
                ));
                let dc_packed = _mm256_permutevar8x32_ps(d, perm);
                _mm256_storeu_ps(dd.add(row_diff_count), dc_packed);
                row_diff_count += nz.count_ones() as usize;
                x += 8;
            }
            raw_diff += row_diff_count;
            for &v in &d_buf[..row_diff_count] {
                mae_acc += v;
            }

            // Transpose r_row ONCE per 8-block group, reuse for both (ref, cand) and (prev_ref, ref),
            // and store directly in transposed layout into prev_ref_luma!
            let prev_row_ptr = prev_ref_luma.as_mut_ptr().add(row_off);
            for g in 0..3 {
                let rc8 = transpose_8x8_stride10_avx2(r_row.as_ptr().add(g * 80));
                let cc8 = transpose_8x8_stride10_avx2(c_row.as_ptr().add(g * 80));
                let (r8, r9) = transpose_8x2_stride10_avx2(r_row.as_ptr().add(g * 80));
                let (c8, c9) = transpose_8x2_stride10_avx2(c_row.as_ptr().add(g * 80));

                let (mut vr, mut vc, mut vrr, mut vcc, mut vrc) =
                    (rc_sr[g], rc_sc[g], rc_ssr[g], rc_ssc[g], rc_sxy[g]);
                for dx in 0..8 {
                    let rv = rc8[dx];
                    let cv = cc8[dx];
                    vr = _mm256_add_ps(vr, rv);
                    vc = _mm256_add_ps(vc, cv);
                    vrr = _mm256_add_ps(vrr, _mm256_mul_ps(rv, rv));
                    vcc = _mm256_add_ps(vcc, _mm256_mul_ps(cv, cv));
                    vrc = _mm256_add_ps(vrc, _mm256_mul_ps(rv, cv));
                }
                for (rv, cv) in [(r8, c8), (r9, c9)] {
                    vr = _mm256_add_ps(vr, rv);
                    vc = _mm256_add_ps(vc, cv);
                    vrr = _mm256_add_ps(vrr, _mm256_mul_ps(rv, rv));
                    vcc = _mm256_add_ps(vcc, _mm256_mul_ps(cv, cv));
                    vrc = _mm256_add_ps(vrc, _mm256_mul_ps(rv, cv));
                }
                rc_sr[g] = vr;
                rc_sc[g] = vc;
                rc_ssr[g] = vrr;
                rc_ssc[g] = vcc;
                rc_sxy[g] = vrc;

                let pbase = prev_row_ptr.add(g * 80);
                if compute_ref_ssim {
                    let (mut pr, mut pc, mut prr, mut pcc, mut prc) =
                        (rr_sr[g], rr_sc[g], rr_ssr[g], rr_ssc[g], rr_sxy[g]);
                    for (dx, &rv) in rc8.iter().enumerate() {
                        let pv = _mm256_loadu_ps(pbase.add(dx * 8));
                        pr = _mm256_add_ps(pr, pv);
                        pc = _mm256_add_ps(pc, rv);
                        prr = _mm256_add_ps(prr, _mm256_mul_ps(pv, pv));
                        pcc = _mm256_add_ps(pcc, _mm256_mul_ps(rv, rv));
                        prc = _mm256_add_ps(prc, _mm256_mul_ps(pv, rv));
                    }
                    for (dx, rv) in [(8usize, r8), (9usize, r9)] {
                        let pv = _mm256_loadu_ps(pbase.add(dx * 8));
                        pr = _mm256_add_ps(pr, pv);
                        pc = _mm256_add_ps(pc, rv);
                        prr = _mm256_add_ps(prr, _mm256_mul_ps(pv, pv));
                        pcc = _mm256_add_ps(pcc, _mm256_mul_ps(rv, rv));
                        prc = _mm256_add_ps(prc, _mm256_mul_ps(pv, rv));
                    }
                    rr_sr[g] = pr;
                    rr_sc[g] = pc;
                    rr_ssr[g] = prr;
                    rr_ssc[g] = pcc;
                    rr_sxy[g] = prc;
                }
                if update_prev {
                    for (dx, &rv) in rc8.iter().enumerate() {
                        _mm256_storeu_ps(pbase.add(dx * 8), rv);
                    }
                    _mm256_storeu_ps(pbase.add(64), r8);
                    _mm256_storeu_ps(pbase.add(72), r9);
                }
            }
        }

        for g in 0..3 {
            let defs = finalize_ssim_8_avx2(rc_sr[g], rc_sc[g], rc_ssr[g], rc_ssc[g], rc_sxy[g], c1, c2);
            for d in defs {
                if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
                    sum_defect_rc += d;
                }
            }
        }
        if compute_ref_ssim {
            for g in 0..3 {
                let defs = finalize_ssim_8_avx2(rr_sr[g], rr_sc[g], rr_ssr[g], rr_ssc[g], rr_sxy[g], c1, c2);
                for d in defs {
                    if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
                        sum_defect_rr += d;
                    }
                }
            }
        }
    }

    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;
    let mut ssim_defect = (sum_defect_rc / n_total).clamp(0.0, 1.0);
    let cand_flat = cand_match as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD;
    let ref_flat = ref_match as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD;
    if cand_flat && !ref_flat {
        ssim_defect = 1.0;
    }

    FrameCompareResult {
        ssim_defect,
        luma_mae: mae_acc / GBA_PIXELS as f32,
        raw_diff,
        in_motion,
        ref_ssim_defect: if compute_ref_ssim {
            Some((sum_defect_rr / n_total).clamp(0.0, 1.0))
        } else {
            None
        },
    }
}

// ─────────────────────────────────────────────────────────────────────────
// AVX-512 kernels (`vpermi2ps` in-register 32-entry LUT + `vpcompress`, `0 ULP`)
// ─────────────────────────────────────────────────────────────────────────

struct LumaLutAvx512 {
    r_lo: __m512,
    r_hi: __m512,
    g_lo: __m512,
    g_hi: __m512,
    b_lo: __m512,
    b_hi: __m512,
}

impl LumaLutAvx512 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn load() -> Self {
        Self {
            r_lo: _mm512_loadu_ps(LUMA_R.as_ptr()),
            r_hi: _mm512_loadu_ps(LUMA_R.as_ptr().add(16)),
            g_lo: _mm512_loadu_ps(LUMA_G.as_ptr()),
            g_hi: _mm512_loadu_ps(LUMA_G.as_ptr().add(16)),
            b_lo: _mm512_loadu_ps(LUMA_B.as_ptr()),
            b_hi: _mm512_loadu_ps(LUMA_B.as_ptr().add(16)),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn luma_16(&self, px: __m512i) -> __m512 {
        let vr = _mm512_permutex2var_ps(self.r_lo, _mm512_srli_epi32::<3>(px), self.r_hi);
        let vg = _mm512_permutex2var_ps(self.g_lo, _mm512_srli_epi32::<11>(px), self.g_hi);
        let vb = _mm512_permutex2var_ps(self.b_lo, _mm512_srli_epi32::<19>(px), self.b_hi);
        _mm512_add_ps(_mm512_add_ps(vr, vg), vb)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn fill_luma_row_avx512(lut: &LumaLutAvx512, src: &[u32; GBA_W], dst: &mut [f32; GBA_W]) {
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < 224 {
        let p0 = _mm512_loadu_si512(sp.add(i) as *const __m512i);
        let p1 = _mm512_loadu_si512(sp.add(i + 16) as *const __m512i);
        _mm512_storeu_ps(dp.add(i), lut.luma_16(p0));
        _mm512_storeu_ps(dp.add(i + 16), lut.luma_16(p1));
        i += 32;
    }
    let p_last = _mm512_loadu_si512(sp.add(224) as *const __m512i);
    _mm512_storeu_ps(dp.add(224), lut.luma_16(p_last));
}

/// Transpose 16 blocks × 8 columns (`dx = 0..8`) into 8 `__m512` vectors.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn transpose_16x8_stride10_avx512(base: *const f32) -> [__m512; 8] {
    let lo = transpose_8x8_stride10_avx2(base);
    let hi = transpose_8x8_stride10_avx2(base.add(80));
    [
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[0]), hi[0]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[1]), hi[1]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[2]), hi[2]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[3]), hi[3]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[4]), hi[4]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[5]), hi[5]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[6]), hi[6]),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo[7]), hi[7]),
    ]
}

/// Transpose 16 blocks × 2 columns (`dx = 8, 9`) into two `__m512` vectors.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn transpose_16x2_stride10_avx512(base: *const f32) -> (__m512, __m512) {
    let (l8, l9) = transpose_8x2_stride10_avx2(base);
    let (h8, h9) = transpose_8x2_stride10_avx2(base.add(80));
    (
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(l8), h8),
        _mm512_insertf32x8::<1>(_mm512_castps256_ps512(l9), h9),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn ssim_floored_avx512(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let lut = LumaLutAvx512::load();
    let c1_s = (0.01 * 255.0f32).powi(2);
    let c2_s = (0.03 * 255.0f32).powi(2);
    let c1_16 = _mm512_set1_ps(c1_s);
    let c2_16 = _mm512_set1_ps(c2_s);
    let c1_8 = _mm256_set1_ps(c1_s);
    let c2_8 = _mm256_set1_ps(c2_s);
    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;

    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut sum_defect = 0.0f32;

    for by in 0..SSIM_BLOCKS_Y {
        let mut sr16 = _mm512_setzero_ps();
        let mut sc16 = _mm512_setzero_ps();
        let mut ssr16 = _mm512_setzero_ps();
        let mut ssc16 = _mm512_setzero_ps();
        let mut sxy16 = _mm512_setzero_ps();

        let mut sr8 = _mm256_setzero_ps();
        let mut sc8 = _mm256_setzero_ps();
        let mut ssr8 = _mm256_setzero_ps();
        let mut ssc8 = _mm256_setzero_ps();
        let mut sxy8 = _mm256_setzero_ps();

        let y0 = by * SSIM_BLOCK;
        for dy in 0..SSIM_BLOCK {
            let off = (y0 + dy) * GBA_W;
            let r_src: &[u32; GBA_W] = &*(ref_fb.as_ptr().add(off) as *const [u32; GBA_W]);
            let c_src: &[u32; GBA_W] = &*(cand_fb.as_ptr().add(off) as *const [u32; GBA_W]);
            fill_luma_row_avx512(&lut, r_src, &mut r_row);
            fill_luma_row_avx512(&lut, c_src, &mut c_row);

            // Blocks 0..16 in ZMM (dx = 0..8, then dx = 8..10; <= 21 ZMMs live -> 0 spills!)
            let r16 = transpose_16x8_stride10_avx512(r_row.as_ptr());
            let c16 = transpose_16x8_stride10_avx512(c_row.as_ptr());
            for dx in 0..8 {
                let rv = r16[dx];
                let cv = c16[dx];
                sr16 = _mm512_add_ps(sr16, rv);
                sc16 = _mm512_add_ps(sc16, cv);
                ssr16 = _mm512_add_ps(ssr16, _mm512_mul_ps(rv, rv));
                ssc16 = _mm512_add_ps(ssc16, _mm512_mul_ps(cv, cv));
                sxy16 = _mm512_add_ps(sxy16, _mm512_mul_ps(rv, cv));
            }
            let (r16_8, r16_9) = transpose_16x2_stride10_avx512(r_row.as_ptr());
            let (c16_8, c16_9) = transpose_16x2_stride10_avx512(c_row.as_ptr());
            for (rv, cv) in [(r16_8, c16_8), (r16_9, c16_9)] {
                sr16 = _mm512_add_ps(sr16, rv);
                sc16 = _mm512_add_ps(sc16, cv);
                ssr16 = _mm512_add_ps(ssr16, _mm512_mul_ps(rv, rv));
                ssc16 = _mm512_add_ps(ssc16, _mm512_mul_ps(cv, cv));
                sxy16 = _mm512_add_ps(sxy16, _mm512_mul_ps(rv, cv));
            }

            // Blocks 16..24 in YMM
            ssim_accum_group8_avx2(
                r_row.as_ptr().add(160),
                c_row.as_ptr().add(160),
                &mut sr8, &mut sc8, &mut ssr8, &mut ssc8, &mut sxy8,
            );
        }

        let d16 = finalize_ssim_16_avx512(sr16, sc16, ssr16, ssc16, sxy16, c1_16, c2_16);
        let d8 = finalize_ssim_8_avx2(sr8, sc8, ssr8, ssc8, sxy8, c1_8, c2_8);
        accumulate_defects_24(&mut sum_defect, &d16, &d8);
    }
    (sum_defect / n_total).clamp(0.0, 1.0)
}

/// Branchless AVX-512 `luma_mae` using `vpcompressd` to pack only `quant5`-differing
/// pixel pairs in exact pixel order (`0 ULP` bit-exact!).
///
/// - On matching pixels (`quant5(r) == quant5(c)`): zero luma conversion and zero serial `vaddss`.
/// - Zero per-chunk branches -> zero branch mispredictions regardless of diff density!
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn luma_mae_avx512(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let lut = LumaLutAvx512::load();
    let qmask = _mm512_set1_epi32(0x00F8_F8F8u32 as i32);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let rp = ref_fb.as_ptr();
    let cp = cand_fb.as_ptr();

    // Process 4 rows (960 px = 3.84 KB each, L1d-hot) per batch to amortize tail handling.
    // +16 padding ensures unaligned 64-byte SIMD loads/stores never overrun.
    const BATCH: usize = GBA_W * 4; // 960 (60 x 16)
    let mut r_nz = [0u32; BATCH + 16];
    let mut c_nz = [0u32; BATCH + 16];
    let mut d_nz = [0.0f32; BATCH + 16];
    let mut acc = 0.0f32;

    let mut base = 0usize;
    while base < GBA_PIXELS {
        let mut cnt = 0usize;
        let r_dst = r_nz.as_mut_ptr();
        let c_dst = c_nz.as_mut_ptr();
        let mut i = 0usize;
        while i < BATCH {
            let rpx = _mm512_loadu_si512(rp.add(base + i) as *const __m512i);
            let cpx = _mm512_loadu_si512(cp.add(base + i) as *const __m512i);
            let nz = _mm512_test_epi32_mask(_mm512_xor_si512(rpx, cpx), qmask);
            // Register-to-register vpcompressd + normal store avoids Zen 4's
            // microcoded memory-destination vpcompressd cliff.
            let r_pack = _mm512_maskz_compress_epi32(nz, rpx);
            let c_pack = _mm512_maskz_compress_epi32(nz, cpx);
            _mm512_storeu_si512(r_dst.add(cnt) as *mut __m512i, r_pack);
            _mm512_storeu_si512(c_dst.add(cnt) as *mut __m512i, c_pack);
            cnt += nz.count_ones() as usize;
            i += 16;
        }

        if cnt > 0 {
            let mut j = 0usize;
            let dp = d_nz.as_mut_ptr();
            while j < cnt {
                let rpx = _mm512_loadu_si512(r_dst.add(j) as *const __m512i);
                let cpx = _mm512_loadu_si512(c_dst.add(j) as *const __m512i);
                let d = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_sub_ps(lut.luma_16(rpx), lut.luma_16(cpx))),
                    abs_mask,
                ));
                _mm512_storeu_ps(dp.add(j), d);
                j += 16;
            }
            for &v in &d_nz[..cnt] {
                acc += v;
            }
        }
        base += BATCH;
    }
    acc / GBA_PIXELS as f32
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn prewitt_row_avx512(
    prev: &[f32; GBA_W],
    curr: &[f32; GBA_W],
    next: &[f32; GBA_W],
    out: &mut [f32; GBA_W],
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn prewitt_px(
        p00: f32, p01: f32, p02: f32,
        p10: f32, p12: f32,
        p20: f32, p21: f32, p22: f32,
    ) -> f32 {
        let gx = (p02 - p00 + p12 - p10 + p22 - p20) / 3.0;
        let gy = (p20 - p00 + p21 - p01 + p22 - p02) / 3.0;
        (gx * gx + gy * gy).sqrt()
    }

    out[0] = prewitt_px(
        prev[0], prev[0], prev[1],
        curr[0], curr[1],
        next[0], next[0], next[1],
    );

    let three = _mm512_set1_ps(3.0);
    let pp = prev.as_ptr();
    let cp = curr.as_ptr();
    let np = next.as_ptr();
    let op = out.as_mut_ptr();
    let mut x = 1usize;
    while x <= GBA_W - 17 {
        let p00 = _mm512_loadu_ps(pp.add(x - 1));
        let p01 = _mm512_loadu_ps(pp.add(x));
        let p02 = _mm512_loadu_ps(pp.add(x + 1));
        let p10 = _mm512_loadu_ps(cp.add(x - 1));
        let p12 = _mm512_loadu_ps(cp.add(x + 1));
        let p20 = _mm512_loadu_ps(np.add(x - 1));
        let p21 = _mm512_loadu_ps(np.add(x));
        let p22 = _mm512_loadu_ps(np.add(x + 1));

        let gx = _mm512_div_ps(
            _mm512_sub_ps(
                _mm512_add_ps(
                    _mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p02, p00), p12), p10),
                    p22,
                ),
                p20,
            ),
            three,
        );
        let gy = _mm512_div_ps(
            _mm512_sub_ps(
                _mm512_add_ps(
                    _mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p20, p00), p21), p01),
                    p22,
                ),
                p02,
            ),
            three,
        );
        let mag = _mm512_sqrt_ps(_mm512_add_ps(_mm512_mul_ps(gx, gx), _mm512_mul_ps(gy, gy)));
        _mm512_storeu_ps(op.add(x), mag);
        x += 16;
    }
    let mask14: __mmask16 = 0x3FFF;
    let p00 = _mm512_maskz_loadu_ps(mask14, pp.add(224));
    let p01 = _mm512_maskz_loadu_ps(mask14, pp.add(225));
    let p02 = _mm512_maskz_loadu_ps(mask14, pp.add(226));
    let p10 = _mm512_maskz_loadu_ps(mask14, cp.add(224));
    let p12 = _mm512_maskz_loadu_ps(mask14, cp.add(226));
    let p20 = _mm512_maskz_loadu_ps(mask14, np.add(224));
    let p21 = _mm512_maskz_loadu_ps(mask14, np.add(225));
    let p22 = _mm512_maskz_loadu_ps(mask14, np.add(226));
    let gx = _mm512_div_ps(
        _mm512_sub_ps(
            _mm512_add_ps(
                _mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p02, p00), p12), p10),
                p22,
            ),
            p20,
        ),
        three,
    );
    let gy = _mm512_div_ps(
        _mm512_sub_ps(
            _mm512_add_ps(
                _mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p20, p00), p21), p01),
                p22,
            ),
            p02,
        ),
        three,
    );
    let mag = _mm512_sqrt_ps(_mm512_add_ps(_mm512_mul_ps(gx, gx), _mm512_mul_ps(gy, gy)));
    _mm512_mask_storeu_ps(op.add(225), mask14, mag);

    let last = GBA_W - 1;
    out[last] = prewitt_px(
        prev[last - 1], prev[last], prev[last],
        curr[last - 1], curr[last],
        next[last - 1], next[last], next[last],
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn gmsd_avx512(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
) -> f32 {
    let lut = LumaLutAvx512::load();
    let mut r_rows = [[0.0f32; GBA_W]; 3];
    let mut c_rows = [[0.0f32; GBA_W]; 3];
    let mut gr_row = [0.0f32; GBA_W];
    let mut gc_row = [0.0f32; GBA_W];

    let row_ptr = |fb: &[u32; GBA_PIXELS], y: usize| -> &[u32; GBA_W] {
        &*(fb.as_ptr().add(y * GBA_W) as *const [u32; GBA_W])
    };

    fill_luma_row_avx512(&lut, row_ptr(ref_fb, 0), &mut r_rows[0]);
    fill_luma_row_avx512(&lut, row_ptr(cand_fb, 0), &mut c_rows[0]);
    fill_luma_row_avx512(&lut, row_ptr(ref_fb, 1), &mut r_rows[1]);
    fill_luma_row_avx512(&lut, row_ptr(cand_fb, 1), &mut c_rows[1]);

    // Write directly into `gms` (no zero-init memset, no per-row copy).
    let mut gms: Vec<f32> = Vec::with_capacity(GBA_PIXELS);
    let gms_ptr = gms.as_mut_ptr();
    let mut mean = 0.0f32;
    let two = _mm512_set1_ps(2.0);
    let tv = _mm512_set1_ps(GMSD_T);

    for y in 0..GBA_H {
        let (prev_i, curr_i, next_i) = if y == 0 {
            (0, 0, 1)
        } else if y + 1 < GBA_H {
            let next_slot = (y + 1) % 3;
            fill_luma_row_avx512(&lut, row_ptr(ref_fb, y + 1), &mut r_rows[next_slot]);
            fill_luma_row_avx512(&lut, row_ptr(cand_fb, y + 1), &mut c_rows[next_slot]);
            ((y - 1) % 3, y % 3, next_slot)
        } else {
            ((y - 1) % 3, y % 3, y % 3)
        };

        prewitt_row_avx512(&r_rows[prev_i], &r_rows[curr_i], &r_rows[next_i], &mut gr_row);
        prewitt_row_avx512(&c_rows[prev_i], &c_rows[curr_i], &c_rows[next_i], &mut gc_row);

        let grp = gr_row.as_ptr();
        let gcp = gc_row.as_ptr();
        let outp = gms_ptr.add(y * GBA_W);
        let mut x = 0usize;
        while x < GBA_W {
            let gr = _mm512_loadu_ps(grp.add(x));
            let gc = _mm512_loadu_ps(gcp.add(x));
            let num = _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(two, gr), gc), tv);
            let den = _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(gr, gr), _mm512_mul_ps(gc, gc)),
                tv,
            );
            _mm512_storeu_ps(outp.add(x), _mm512_div_ps(num, den));
            x += 16;
        }
        let row_slice = core::slice::from_raw_parts(outp, GBA_W);
        for &v in row_slice {
            mean += v;
        }
    }
    // SAFETY: Every element 0..GBA_PIXELS was written by the loop above.
    gms.set_len(GBA_PIXELS);

    let n = GBA_PIXELS as f32;
    mean /= n;
    let mean_v = _mm512_set1_ps(mean);
    let mut var = 0.0f32;
    let mut tmp = [0.0f32; 16];
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let v = _mm512_loadu_ps(gms_ptr.add(i));
        let d = _mm512_sub_ps(v, mean_v);
        _mm512_storeu_ps(tmp.as_mut_ptr(), _mm512_mul_ps(d, d));
        for &s in &tmp {
            var += s;
        }
        i += 16;
    }
    (var / n).sqrt()
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn ref_in_motion_avx512(
    prev: &[u32; GBA_PIXELS],
    curr: &[u32; GBA_PIXELS],
) -> bool {
    let qmask = _mm512_set1_epi32(0x00F8_F8F8u32 as i32);
    let pp = prev.as_ptr();
    let cp = curr.as_ptr();
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let a = _mm512_loadu_si512(pp.add(i) as *const __m512i);
        let b = _mm512_loadu_si512(cp.add(i) as *const __m512i);
        if _mm512_test_epi32_mask(_mm512_xor_si512(a, b), qmask) != 0 {
            return true;
        }
        i += 16;
    }
    false
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn diff_frame_avx512(
    a: &[u32; GBA_PIXELS],
    b: &[u32; GBA_PIXELS],
) -> usize {
    let qmask = _mm512_set1_epi32(0x00F8_F8F8u32 as i32);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut diff_count = 0usize;
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let a0 = _mm512_loadu_si512(ap.add(i) as *const __m512i);
        let b0 = _mm512_loadu_si512(bp.add(i) as *const __m512i);
        let a1 = _mm512_loadu_si512(ap.add(i + 16) as *const __m512i);
        let b1 = _mm512_loadu_si512(bp.add(i + 16) as *const __m512i);
        let m0 = _mm512_test_epi32_mask(_mm512_xor_si512(a0, b0), qmask);
        let m1 = _mm512_test_epi32_mask(_mm512_xor_si512(a1, b1), qmask);
        diff_count += (m0.count_ones() + m1.count_ones()) as usize;
        i += 32;
    }
    diff_count
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn is_flat_frame_avx512(fb: &[u32; GBA_PIXELS]) -> bool {
    let first = _mm512_set1_epi32(fb[0] as i32);
    let p = fb.as_ptr();
    let mut matching = 0usize;
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let v0 = _mm512_loadu_si512(p.add(i) as *const __m512i);
        let v1 = _mm512_loadu_si512(p.add(i + 16) as *const __m512i);
        let m0 = _mm512_cmpeq_epi32_mask(v0, first);
        let m1 = _mm512_cmpeq_epi32_mask(v1, first);
        matching += (m0.count_ones() + m1.count_ones()) as usize;
        i += 32;
    }
    matching as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD
}

/// Branchless single-pass AVX-512 fused `lockstep()` frame comparator (`0 ULP` bit-exact).
///
/// Key optimizations:
/// - `vpermi2ps` in-register 32-entry BT.601 luma LUT (0 memory LUT loads)
/// - `vpcompressps` branchless non-zero MAE packing (0 branch mispredicts + skips matching pixels!)
/// - `prev_ref_luma` stored in transposed block-column layout (`[160 rows][160 + 80 floats]`):
///   `r_row` is transposed ONCE per row and reused for both `(ref, cand)` and `(prev_ref, ref)`,
///   while `prev_ref` requires ZERO transpose!
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn compare_frame_fused_avx512(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
    prev_ref_fb: &mut [u32; GBA_PIXELS],
    prev_ref_luma: &mut [f32; GBA_PIXELS],
    frame: u32,
) -> FrameCompareResult {
    let in_motion = frame == 0 || ref_in_motion_avx512(prev_ref_fb, ref_fb);
    let compute_ref_ssim = frame > 0 && in_motion;
    let update_prev = frame == 0 || in_motion;

    let lut = LumaLutAvx512::load();
    let c1_s = (0.01 * 255.0f32).powi(2);
    let c2_s = (0.03 * 255.0f32).powi(2);
    let c1_16 = _mm512_set1_ps(c1_s);
    let c2_16 = _mm512_set1_ps(c2_s);
    let c1_8 = _mm256_set1_ps(c1_s);
    let c2_8 = _mm256_set1_ps(c2_s);
    let qmask = _mm512_set1_epi32(0x00F8_F8F8u32 as i32);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let cand0 = _mm512_set1_epi32(cand_fb[0] as i32);
    let ref0 = _mm512_set1_epi32(ref_fb[0] as i32);

    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut nz_diffs = [0.0f32; GBA_W + 16];
    let mut sum_defect_rc = 0.0f32;
    let mut sum_defect_rr = 0.0f32;
    let mut mae_acc = 0.0f32;
    let mut raw_diff = 0usize;
    let mut cand_match = 0usize;
    let mut ref_match = 0usize;

    for by in 0..SSIM_BLOCKS_Y {
        let mut rc_sr16 = _mm512_setzero_ps();
        let mut rc_sc16 = _mm512_setzero_ps();
        let mut rc_ssr16 = _mm512_setzero_ps();
        let mut rc_ssc16 = _mm512_setzero_ps();
        let mut rc_sxy16 = _mm512_setzero_ps();
        let mut rc_sr8 = _mm256_setzero_ps();
        let mut rc_sc8 = _mm256_setzero_ps();
        let mut rc_ssr8 = _mm256_setzero_ps();
        let mut rc_ssc8 = _mm256_setzero_ps();
        let mut rc_sxy8 = _mm256_setzero_ps();

        let mut rr_sr16 = _mm512_setzero_ps();
        let mut rr_sc16 = _mm512_setzero_ps();
        let mut rr_ssr16 = _mm512_setzero_ps();
        let mut rr_ssc16 = _mm512_setzero_ps();
        let mut rr_sxy16 = _mm512_setzero_ps();
        let mut rr_sr8 = _mm256_setzero_ps();
        let mut rr_sc8 = _mm256_setzero_ps();
        let mut rr_ssr8 = _mm256_setzero_ps();
        let mut rr_ssc8 = _mm256_setzero_ps();
        let mut rr_sxy8 = _mm256_setzero_ps();

        let y0 = by * SSIM_BLOCK;
        for dy in 0..SSIM_BLOCK {
            let row_off = (y0 + dy) * GBA_W;
            let rp = ref_fb.as_ptr().add(row_off);
            let cp = cand_fb.as_ptr().add(row_off);
            let pfb = prev_ref_fb.as_mut_ptr().add(row_off);
            let dr = r_row.as_mut_ptr();
            let dc = c_row.as_mut_ptr();
            let nz_ptr = nz_diffs.as_mut_ptr();
            let mut row_nz = 0usize;

            // 100% branchless pixel pass: luma + flat counts + quant5 diff + vpcompressps MAE
            let mut x = 0usize;
            while x < GBA_W {
                let rpx = _mm512_loadu_si512(rp.add(x) as *const __m512i);
                let cpx = _mm512_loadu_si512(cp.add(x) as *const __m512i);
                if update_prev {
                    _mm512_storeu_si512(pfb.add(x) as *mut __m512i, rpx);
                }

                cand_match += _mm512_cmpeq_epi32_mask(cpx, cand0).count_ones() as usize;
                ref_match += _mm512_cmpeq_epi32_mask(rpx, ref0).count_ones() as usize;
                let nz = _mm512_test_epi32_mask(_mm512_xor_si512(rpx, cpx), qmask);

                let rl = lut.luma_16(rpx);
                let cl = lut.luma_16(cpx);
                _mm512_storeu_ps(dr.add(x), rl);
                _mm512_storeu_ps(dc.add(x), cl);

                let d = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_sub_ps(rl, cl)),
                    abs_mask,
                ));
                let d_pack = _mm512_maskz_compress_ps(nz, d);
                _mm512_storeu_ps(nz_ptr.add(row_nz), d_pack);
                row_nz += nz.count_ones() as usize;
                x += 16;
            }
            raw_diff += row_nz;
            for &v in &nz_diffs[..row_nz] {
                mae_acc += v;
            }

            // Blocks 0..16 (ZMM): transpose r ONCE, reuse for (ref, cand) and (prev_ref, ref)!
            let prev_p = prev_ref_luma.as_mut_ptr().add(row_off);
            {
                let r16 = transpose_16x8_stride10_avx512(r_row.as_ptr());
                let c16 = transpose_16x8_stride10_avx512(c_row.as_ptr());
                for dx in 0..8 {
                    let rv = r16[dx];
                    let cv = c16[dx];
                    rc_sr16 = _mm512_add_ps(rc_sr16, rv);
                    rc_sc16 = _mm512_add_ps(rc_sc16, cv);
                    rc_ssr16 = _mm512_add_ps(rc_ssr16, _mm512_mul_ps(rv, rv));
                    rc_ssc16 = _mm512_add_ps(rc_ssc16, _mm512_mul_ps(cv, cv));
                    rc_sxy16 = _mm512_add_ps(rc_sxy16, _mm512_mul_ps(rv, cv));
                }
                if compute_ref_ssim {
                    for (dx, &rv) in r16.iter().enumerate() {
                        let pv = _mm512_loadu_ps(prev_p.add(dx * 16));
                        rr_sr16 = _mm512_add_ps(rr_sr16, pv);
                        rr_sc16 = _mm512_add_ps(rr_sc16, rv);
                        rr_ssr16 = _mm512_add_ps(rr_ssr16, _mm512_mul_ps(pv, pv));
                        rr_ssc16 = _mm512_add_ps(rr_ssc16, _mm512_mul_ps(rv, rv));
                        rr_sxy16 = _mm512_add_ps(rr_sxy16, _mm512_mul_ps(pv, rv));
                    }
                }
                if update_prev {
                    for (dx, &rv) in r16.iter().enumerate() {
                        _mm512_storeu_ps(prev_p.add(dx * 16), rv);
                    }
                }

                let (r16_8, r16_9) = transpose_16x2_stride10_avx512(r_row.as_ptr());
                let (c16_8, c16_9) = transpose_16x2_stride10_avx512(c_row.as_ptr());
                for (rv, cv) in [(r16_8, c16_8), (r16_9, c16_9)] {
                    rc_sr16 = _mm512_add_ps(rc_sr16, rv);
                    rc_sc16 = _mm512_add_ps(rc_sc16, cv);
                    rc_ssr16 = _mm512_add_ps(rc_ssr16, _mm512_mul_ps(rv, rv));
                    rc_ssc16 = _mm512_add_ps(rc_ssc16, _mm512_mul_ps(cv, cv));
                    rc_sxy16 = _mm512_add_ps(rc_sxy16, _mm512_mul_ps(rv, cv));
                }
                if compute_ref_ssim {
                    for (dx, rv) in [(8usize, r16_8), (9usize, r16_9)] {
                        let pv = _mm512_loadu_ps(prev_p.add(dx * 16));
                        rr_sr16 = _mm512_add_ps(rr_sr16, pv);
                        rr_sc16 = _mm512_add_ps(rr_sc16, rv);
                        rr_ssr16 = _mm512_add_ps(rr_ssr16, _mm512_mul_ps(pv, pv));
                        rr_ssc16 = _mm512_add_ps(rr_ssc16, _mm512_mul_ps(rv, rv));
                        rr_sxy16 = _mm512_add_ps(rr_sxy16, _mm512_mul_ps(pv, rv));
                    }
                }
                if update_prev {
                    _mm512_storeu_ps(prev_p.add(128), r16_8);
                    _mm512_storeu_ps(prev_p.add(144), r16_9);
                }
            }

            // Blocks 16..24 (YMM): transpose r ONCE, reuse for both!
            let prev_p8 = prev_p.add(160);
            {
                let r8v = transpose_8x8_stride10_avx2(r_row.as_ptr().add(160));
                let c8v = transpose_8x8_stride10_avx2(c_row.as_ptr().add(160));
                for dx in 0..8 {
                    let rv = r8v[dx];
                    let cv = c8v[dx];
                    rc_sr8 = _mm256_add_ps(rc_sr8, rv);
                    rc_sc8 = _mm256_add_ps(rc_sc8, cv);
                    rc_ssr8 = _mm256_add_ps(rc_ssr8, _mm256_mul_ps(rv, rv));
                    rc_ssc8 = _mm256_add_ps(rc_ssc8, _mm256_mul_ps(cv, cv));
                    rc_sxy8 = _mm256_add_ps(rc_sxy8, _mm256_mul_ps(rv, cv));
                }
                if compute_ref_ssim {
                    for (dx, &rv) in r8v.iter().enumerate() {
                        let pv = _mm256_loadu_ps(prev_p8.add(dx * 8));
                        rr_sr8 = _mm256_add_ps(rr_sr8, pv);
                        rr_sc8 = _mm256_add_ps(rr_sc8, rv);
                        rr_ssr8 = _mm256_add_ps(rr_ssr8, _mm256_mul_ps(pv, pv));
                        rr_ssc8 = _mm256_add_ps(rr_ssc8, _mm256_mul_ps(rv, rv));
                        rr_sxy8 = _mm256_add_ps(rr_sxy8, _mm256_mul_ps(pv, rv));
                    }
                }
                if update_prev {
                    for (dx, &rv) in r8v.iter().enumerate() {
                        _mm256_storeu_ps(prev_p8.add(dx * 8), rv);
                    }
                }

                let (r8_8, r8_9) = transpose_8x2_stride10_avx2(r_row.as_ptr().add(160));
                let (c8_8, c8_9) = transpose_8x2_stride10_avx2(c_row.as_ptr().add(160));
                for (rv, cv) in [(r8_8, c8_8), (r8_9, c8_9)] {
                    rc_sr8 = _mm256_add_ps(rc_sr8, rv);
                    rc_sc8 = _mm256_add_ps(rc_sc8, cv);
                    rc_ssr8 = _mm256_add_ps(rc_ssr8, _mm256_mul_ps(rv, rv));
                    rc_ssc8 = _mm256_add_ps(rc_ssc8, _mm256_mul_ps(cv, cv));
                    rc_sxy8 = _mm256_add_ps(rc_sxy8, _mm256_mul_ps(rv, cv));
                }
                if compute_ref_ssim {
                    for (dx, rv) in [(8usize, r8_8), (9usize, r8_9)] {
                        let pv = _mm256_loadu_ps(prev_p8.add(dx * 8));
                        rr_sr8 = _mm256_add_ps(rr_sr8, pv);
                        rr_sc8 = _mm256_add_ps(rr_sc8, rv);
                        rr_ssr8 = _mm256_add_ps(rr_ssr8, _mm256_mul_ps(pv, pv));
                        rr_ssc8 = _mm256_add_ps(rr_ssc8, _mm256_mul_ps(rv, rv));
                        rr_sxy8 = _mm256_add_ps(rr_sxy8, _mm256_mul_ps(pv, rv));
                    }
                }
                if update_prev {
                    _mm256_storeu_ps(prev_p8.add(64), r8_8);
                    _mm256_storeu_ps(prev_p8.add(72), r8_9);
                }
            }
        }

        let d16 = finalize_ssim_16_avx512(rc_sr16, rc_sc16, rc_ssr16, rc_ssc16, rc_sxy16, c1_16, c2_16);
        let d8 = finalize_ssim_8_avx2(rc_sr8, rc_sc8, rc_ssr8, rc_ssc8, rc_sxy8, c1_8, c2_8);
        accumulate_defects_24(&mut sum_defect_rc, &d16, &d8);
        if compute_ref_ssim {
            let rd16 = finalize_ssim_16_avx512(rr_sr16, rr_sc16, rr_ssr16, rr_ssc16, rr_sxy16, c1_16, c2_16);
            let rd8 = finalize_ssim_8_avx2(rr_sr8, rr_sc8, rr_ssr8, rr_ssc8, rr_sxy8, c1_8, c2_8);
            accumulate_defects_24(&mut sum_defect_rr, &rd16, &rd8);
        }
    }

    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;
    let mut ssim_defect = (sum_defect_rc / n_total).clamp(0.0, 1.0);
    let cand_flat = cand_match as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD;
    let ref_flat = ref_match as f64 / GBA_PIXELS as f64 >= FLAT_FRAME_THRESHOLD;
    if cand_flat && !ref_flat {
        ssim_defect = 1.0;
    }

    FrameCompareResult {
        ssim_defect,
        luma_mae: mae_acc / GBA_PIXELS as f32,
        raw_diff,
        in_motion,
        ref_ssim_defect: if compute_ref_ssim {
            Some((sum_defect_rr / n_total).clamp(0.0, 1.0))
        } else {
            None
        },
    }
}
