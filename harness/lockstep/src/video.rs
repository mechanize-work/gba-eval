//! Structural frame comparison.
//!
//! Per-frame score is `ssim_floored` — classical block SSIM (Wang et al.
//! 2004) on 10×10 non-overlapping blocks with a sub-JND perceptual floor,
//! computed on 8-bit-expanded luma after 5-bit quantization. The
//! quantization kills 5→8 channel-expansion differences (different
//! emulators pick `c<<3`, `(c<<3)|(c>>2)`, or `c*255/31`); the canonical
//! `(c<<3)|(c>>2)` expansion is applied before luma projection so SSIM's
//! published stabilization constants land on the scale they were
//! calibrated for.
//!
//! GMSD (Xue et al. 2014) is still available as `gmsd()` for
//! experimental use, but is not the scored metric.
//!
//! The metric targets structural/edge fidelity. It is intentionally less
//! sensitive to uniform global rendering drift (same edges, shifted luma)
//! — those cases show up in the `audit_luma_mae` diagnostic instead.

use crate::{GBA_H, GBA_PIXELS, GBA_W};

/// Published GMSD constant. Calibrated for 8-bit luma; we run on
/// `(c<<3)|(c>>2)`-expanded luma so T lands on its intended scale.
pub const GMSD_T: f32 = 170.0;

/// Canonical 5→8 expansion used after quantization. Matches the GBA's
/// own "double the top bits into the bottom bits" rule that real
/// hardware and most reference docs assume.
#[inline]
const fn expand5(c5: u8) -> u8 {
    (c5 << 3) | (c5 >> 2)
}

/// Compile-time generator for 5-bit channel → BT.601 luma contribution LUTs.
/// Derivation: for each 5-bit channel `c in 0..32`, `expand5(c) = (c << 3) | (c >> 2)`
/// lies in `[0, 255]` (exact in IEEE-754 binary32), and `coeff * (expand5(c) as f32)`
/// reproduces the exact binary32 product of `0.299 * r`, `0.587 * g`, or `0.114 * b`
/// with 0 ULP drift.
const fn make_luma_lut(coeff: f32) -> [f32; 32] {
    let mut table = [0.0f32; 32];
    let mut c = 0usize;
    while c < 32 {
        table[c] = coeff * (expand5(c as u8) as f32);
        c += 1;
    }
    table
}

pub(crate) const LUMA_R: [f32; 32] = make_luma_lut(0.299);
pub(crate) const LUMA_G: [f32; 32] = make_luma_lut(0.587);
pub(crate) const LUMA_B: [f32; 32] = make_luma_lut(0.114);

/// 5-bit-quantize, canonical 5→8 expand, and project one `0xAABBGGRR` pixel to
/// BT.601 luma in `[0, 255]`. Exact binary32 match (`0 ULP`) to
/// `0.299 * r + 0.587 * g + 0.114 * b`.
#[inline(always)]
pub(crate) fn pixel_luma(px: u32) -> f32 {
    let r5 = ((px >> 3) & 0x1F) as usize;
    let g5 = ((px >> 11) & 0x1F) as usize;
    let b5 = ((px >> 19) & 0x1F) as usize;
    (LUMA_R[r5] + LUMA_G[g5]) + LUMA_B[b5]
}

/// Convert one 240-pixel scanline to BT.601 luma in-place.
/// Uses pure integer bit-ops + `f32` arithmetic (`expand5`) so LLVM auto-vectorizes
/// all 240 pixels (`30 × 8` AVX2 lanes / `60 × 4` NEON lanes) with `0 ULP` exactness.
#[inline]
fn fill_luma_row(src: &[u32; GBA_W], dst: &mut [f32; GBA_W]) {
    for i in 0..GBA_W {
        let px = src[i];
        let r5 = (px >> 3) & 0x1F;
        let g5 = (px >> 11) & 0x1F;
        let b5 = (px >> 19) & 0x1F;
        let r = ((r5 << 3) | (r5 >> 2)) as f32;
        let g = ((g5 << 3) | (g5 >> 2)) as f32;
        let b = ((b5 << 3) | (b5 >> 2)) as f32;
        dst[i] = (0.299 * r + 0.587 * g) + 0.114 * b;
    }
}

/// Prewitt 3×3 gradient magnitude on a single scanline, given the three adjacent
/// luma rows `(prev, curr, next)` with replicated left/right boundaries.
///
/// The interior loop (`1..GBA_W - 1`, 99.2% of pixels) is completely branchless
/// and preserves the exact left-to-right summation order of the reference Prewitt
/// kernels:
///
/// ```text
///     hx = (1/3)·[  1  0 -1  ;  1  0 -1  ;  1  0 -1 ]
///     hy = (1/3)·[  1  1  1  ;  0  0  0  ; -1 -1 -1 ]
/// ```
#[inline]
fn prewitt_row(
    prev: &[f32; GBA_W],
    curr: &[f32; GBA_W],
    next: &[f32; GBA_W],
    out: &mut [f32; GBA_W],
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn prewitt_px(
        p00: f32,
        p01: f32,
        p02: f32,
        p10: f32,
        p12: f32,
        p20: f32,
        p21: f32,
        p22: f32,
    ) -> f32 {
        let gx = (p02 - p00 + p12 - p10 + p22 - p20) / 3.0;
        let gy = (p20 - p00 + p21 - p01 + p22 - p02) / 3.0;
        (gx * gx + gy * gy).sqrt()
    }

    // Left boundary x = 0 (replicated x - 1 -> 0).
    out[0] = prewitt_px(
        prev[0], prev[0], prev[1],
        curr[0], curr[1],
        next[0], next[0], next[1],
    );

    // Branchless interior x = 1..GBA_W - 1 using fixed-length sub-slices so
    // LLVM eliminates all bounds checks and auto-vectorizes the 3×3 stencil.
    let n_int = GBA_W - 2;
    let (p0m, p0c, p0p) = (&prev[..n_int], &prev[1..n_int + 1], &prev[2..n_int + 2]);
    let (p1m, p1p) = (&curr[..n_int], &curr[2..n_int + 2]);
    let (p2m, p2c, p2p) = (&next[..n_int], &next[1..n_int + 1], &next[2..n_int + 2]);
    let out_int = &mut out[1..n_int + 1];
    for i in 0..n_int {
        out_int[i] = prewitt_px(
            p0m[i], p0c[i], p0p[i],
            p1m[i], p1p[i],
            p2m[i], p2c[i], p2p[i],
        );
    }

    // Right boundary x = GBA_W - 1 (replicated x + 1 -> GBA_W - 1).
    let last = GBA_W - 1;
    out[last] = prewitt_px(
        prev[last - 1], prev[last], prev[last],
        curr[last - 1], curr[last],
        next[last - 1], next[last], next[last],
    );
}

/// Gradient Magnitude Similarity Deviation between two framebuffers.
///
/// Returns 0.0 for bit-identical (after 5-bit quantization) frames, up
/// to ~0.3+ for structurally different scenes. The value is the
/// standard deviation of the per-pixel GMS map — a uniformly-damaged
/// frame still has low deviation; a frame with *locally* concentrated
/// damage (missing sprite, corrupted HUD) produces a high deviation
/// because the GMS map is split between "matching" and "broken"
/// regions. This is why the deviation-pooled form is more sensitive to
/// salient local defects than a mean-pooled gradient similarity would
/// be — see the GMSD paper's Figure 4.
pub fn gmsd(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::video_simd::has_avx512() {
            // SAFETY: AVX-512F+BW+VL runtime-checked above.
            return unsafe { crate::video_simd::gmsd_avx512(ref_fb, cand_fb) };
        }
        if crate::video_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe { crate::video_simd::gmsd_avx2(ref_fb, cand_fb) };
        }
    }
    gmsd_scalar(ref_fb, cand_fb)
}

pub(crate) fn gmsd_scalar(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    // 3-row rolling luma ring buffers eliminate 4 full-frame heap allocations
    // (ref_luma, cand_luma, gr, gc = 614.4 KiB/call) while keeping only the
    // single GMS map buffer needed for the exact two-pass variance.
    let mut r_rows = [[0.0f32; GBA_W]; 3];
    let mut c_rows = [[0.0f32; GBA_W]; 3];
    let mut gr_row = [0.0f32; GBA_W];
    let mut gc_row = [0.0f32; GBA_W];

    #[inline(always)]
    fn row_slice(fb: &[u32; GBA_PIXELS], y: usize) -> &[u32; GBA_W] {
        fb[y * GBA_W..(y + 1) * GBA_W].try_into().unwrap()
    }

    fill_luma_row(row_slice(ref_fb, 0), &mut r_rows[0]);
    fill_luma_row(row_slice(cand_fb, 0), &mut c_rows[0]);
    fill_luma_row(row_slice(ref_fb, 1), &mut r_rows[1]);
    fill_luma_row(row_slice(cand_fb, 1), &mut c_rows[1]);

    let mut gms = vec![0.0f32; GBA_PIXELS];
    let mut mean = 0.0f32;

    for y in 0..GBA_H {
        let (prev_i, curr_i, next_i) = if y == 0 {
            (0, 0, 1)
        } else if y + 1 < GBA_H {
            let next_slot = (y + 1) % 3;
            fill_luma_row(row_slice(ref_fb, y + 1), &mut r_rows[next_slot]);
            fill_luma_row(row_slice(cand_fb, y + 1), &mut c_rows[next_slot]);
            ((y - 1) % 3, y % 3, next_slot)
        } else {
            ((y - 1) % 3, y % 3, y % 3)
        };

        prewitt_row(&r_rows[prev_i], &r_rows[curr_i], &r_rows[next_i], &mut gr_row);
        prewitt_row(&c_rows[prev_i], &c_rows[curr_i], &c_rows[next_i], &mut gc_row);

        let gms_row = &mut gms[y * GBA_W..(y + 1) * GBA_W];
        for x in 0..GBA_W {
            let gr = gr_row[x];
            let gc = gc_row[x];
            let num = 2.0 * gr * gc + GMSD_T;
            let den = gr * gr + gc * gc + GMSD_T;
            gms_row[x] = num / den;
        }
        for &v in gms_row.iter() {
            mean += v;
        }
    }

    let n = GBA_PIXELS as f32;
    mean /= n;
    let mut var = 0.0f32;
    for &v in &gms {
        let d = v - mean;
        var += d * d;
    }
    // Per the paper, GMSD is sqrt(variance) of the GMS map. 1 − mean(GMS)
    // would be the GMSM (gradient magnitude similarity mean) form, which
    // the paper explicitly argues is less sensitive than the deviation.
    (var / n).sqrt()
}

/// Per-block perceptual floor for `ssim_floored`. Block defects
/// below this are treated as sub-JND and contribute zero.
pub const SSIM_FLOORED_PERCEPTUAL_FLOOR: f32 = 0.15;

/// Block size for `ssim_floored`. The 240×160 frame splits into
/// 24×16 = 384 non-overlapping 10×10 blocks.
const SSIM_FLOORED_BLOCK: usize = 10;
const SSIM_BLOCKS_X: usize = GBA_W / SSIM_FLOORED_BLOCK;
const SSIM_BLOCKS_Y: usize = GBA_H / SSIM_FLOORED_BLOCK;

/// Classical L·C·S block SSIM with a sub-JND floor, averaged over
/// all non-overlapping 10×10 blocks. Inputs are the quant5 + BT.601
/// luma shared with the legacy GMSD path so both metrics speak the
/// same pixel units.
///
/// Aggregation: per block, compute 1 − SSIM_block; contribute it if
/// ≥ PERCEPTUAL_FLOOR, else zero. Mean over blocks. Result is a
/// structural defect in [0, 1].
pub fn ssim_floored(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::video_simd::has_avx512() {
            // SAFETY: AVX-512F+BW+VL runtime-checked above.
            return unsafe { crate::video_simd::ssim_floored_avx512(ref_fb, cand_fb) };
        }
        if crate::video_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe { crate::video_simd::ssim_floored_avx2(ref_fb, cand_fb) };
        }
    }
    ssim_floored_scalar(ref_fb, cand_fb)
}

pub(crate) fn ssim_floored_scalar(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    // Wang et al. 2004 constants on an 8-bit luma range. Same as
    // the reference SSIM paper; K1=0.01, K2=0.03.
    let c1 = (0.01 * 255.0f32).powi(2);
    let c2 = (0.03 * 255.0f32).powi(2);
    let n = (SSIM_FLOORED_BLOCK * SSIM_FLOORED_BLOCK) as f32;
    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;

    // Band-fused 10-row strip evaluation: zero heap allocations (~2.4 KiB stack),
    // sequential scanline luma conversion, and exact per-block (dy, dx) accumulation order.
    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut sum_defect = 0.0f32;

    for by in 0..SSIM_BLOCKS_Y {
        let mut s_r = [0.0f32; SSIM_BLOCKS_X];
        let mut s_c = [0.0f32; SSIM_BLOCKS_X];
        let mut ss_r = [0.0f32; SSIM_BLOCKS_X];
        let mut ss_c = [0.0f32; SSIM_BLOCKS_X];
        let mut sxy = [0.0f32; SSIM_BLOCKS_X];

        let y0 = by * SSIM_FLOORED_BLOCK;
        for dy in 0..SSIM_FLOORED_BLOCK {
            let row_start = (y0 + dy) * GBA_W;
            let r_src: &[u32; GBA_W] = ref_fb[row_start..row_start + GBA_W].try_into().unwrap();
            let c_src: &[u32; GBA_W] = cand_fb[row_start..row_start + GBA_W].try_into().unwrap();
            fill_luma_row(r_src, &mut r_row);
            fill_luma_row(c_src, &mut c_row);

            for bx in 0..SSIM_BLOCKS_X {
                let x0 = bx * SSIM_FLOORED_BLOCK;
                let mut ar = s_r[bx];
                let mut ac = s_c[bx];
                let mut arr = ss_r[bx];
                let mut acc = ss_c[bx];
                let mut arc = sxy[bx];
                for dx in 0..SSIM_FLOORED_BLOCK {
                    let rv = r_row[x0 + dx];
                    let cv = c_row[x0 + dx];
                    ar += rv;
                    ac += cv;
                    arr += rv * rv;
                    acc += cv * cv;
                    arc += rv * cv;
                }
                s_r[bx] = ar;
                s_c[bx] = ac;
                ss_r[bx] = arr;
                ss_c[bx] = acc;
                sxy[bx] = arc;
            }
        }

        for bx in 0..SSIM_BLOCKS_X {
            let mu_r = s_r[bx] / n;
            let mu_c = s_c[bx] / n;
            let var_r = (ss_r[bx] / n - mu_r * mu_r).max(0.0);
            let var_c = (ss_c[bx] / n - mu_c * mu_c).max(0.0);
            let cov = sxy[bx] / n - mu_r * mu_c;
            let l = (2.0 * mu_r * mu_c + c1) / (mu_r * mu_r + mu_c * mu_c + c1);
            let cs = (2.0 * cov + c2) / (var_r + var_c + c2);
            let block_ssim = (l * cs).clamp(0.0, 1.0);
            let block_defect = 1.0 - block_ssim;
            if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
                sum_defect += block_defect;
            }
        }
    }
    (sum_defect / n_total).clamp(0.0, 1.0)
}

/// Mean per-pixel luma absolute error. Audit-only diagnostic: a
/// candidate that gets edge structure right but applies a small
/// systematic luma shift can still score high on `ssim_floored` (the
/// CS term dominates within each block) while producing a non-zero
/// MAE here, and that's the signal we want to see separately from the
/// main score.
///
/// Runs on the same quant-and-expand luma as `ssim_floored`, so both
/// diagnostics speak the same units.
pub fn luma_mae(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::video_simd::has_avx512() {
            // SAFETY: AVX-512F+BW+VL runtime-checked above.
            return unsafe { crate::video_simd::luma_mae_avx512(ref_fb, cand_fb) };
        }
        if crate::video_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe { crate::video_simd::luma_mae_avx2(ref_fb, cand_fb) };
        }
    }
    luma_mae_scalar(ref_fb, cand_fb)
}

pub(crate) fn luma_mae_scalar(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    let mut acc = 0.0f32;
    for (&rp, &cp) in ref_fb.iter().zip(cand_fb.iter()) {
        if ((rp ^ cp) & 0x00F8_F8F8) != 0 {
            acc += (pixel_luma(rp) - pixel_luma(cp)).abs();
        }
    }
    acc / GBA_PIXELS as f32
}

/// Combined outputs of a single-pass fused `lockstep()` video frame comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameCompareResult {
    pub ssim_defect: f32,
    pub luma_mae: f32,
    pub raw_diff: usize,
    pub in_motion: bool,
    pub ref_ssim_defect: Option<f32>,
}

/// Prime `prev_ref_fb` and `prev_ref_luma` (matching the active SIMD layout) from `fb`
/// so a worker thread starting at frame `start > 0` matches sequential `lockstep()` bit-for-bit.
fn prime_prev_ref(
    fb: &[u32; GBA_PIXELS],
    prev_ref_fb: &mut [u32; GBA_PIXELS],
    prev_ref_luma: &mut [f32; GBA_PIXELS],
) {
    // Calling `compare_frame_fused` with `frame = 0` populates `prev_ref_fb` and `prev_ref_luma`
    // in the exact layout expected by the active backend (scalar, AVX2, or AVX-512).
    let _ = compare_frame_fused(fb, fb, prev_ref_fb, prev_ref_luma, 0);
}

/// Compare a sequence of `(ref_frames[i], cand_frames[i])` pairs across `threads` worker
/// threads using `std::thread::scope` (zero external dependencies, `0 ULP` bit-exact to
/// sequential `lockstep()`).
pub fn compare_frames_parallel(
    ref_frames: &[&[u32; GBA_PIXELS]],
    cand_frames: &[&[u32; GBA_PIXELS]],
    threads: usize,
) -> Vec<FrameCompareResult> {
    let n = ref_frames.len().min(cand_frames.len());
    if n == 0 {
        return Vec::new();
    }
    let nt = threads.clamp(1, n);
    if nt == 1 {
        let mut prev_fb: Box<[u32; GBA_PIXELS]> = vec![0u32; GBA_PIXELS]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let mut prev_luma: Box<[f32; GBA_PIXELS]> = vec![0.0f32; GBA_PIXELS]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let mut out = Vec::with_capacity(n);
        for f in 0..n {
            out.push(compare_frame_fused(
                ref_frames[f],
                cand_frames[f],
                &mut prev_fb,
                &mut prev_luma,
                f as u32,
            ));
        }
        return out;
    }

    let chunk = n.div_ceil(nt);
    let mut results = vec![
        FrameCompareResult {
            ssim_defect: 0.0,
            luma_mae: 0.0,
            raw_diff: 0,
            in_motion: false,
            ref_ssim_defect: None,
        };
        n
    ];

    std::thread::scope(|s| {
        for (tid, out_chunk) in results.chunks_mut(chunk).enumerate() {
            let start = tid * chunk;
            s.spawn(move || {
                let mut prev_fb: Box<[u32; GBA_PIXELS]> = vec![0u32; GBA_PIXELS]
                    .into_boxed_slice()
                    .try_into()
                    .unwrap();
                let mut prev_luma: Box<[f32; GBA_PIXELS]> = vec![0.0f32; GBA_PIXELS]
                    .into_boxed_slice()
                    .try_into()
                    .unwrap();
                if start > 0 {
                    prime_prev_ref(ref_frames[start - 1], &mut prev_fb, &mut prev_luma);
                }
                for (offset, slot) in out_chunk.iter_mut().enumerate() {
                    let f = start + offset;
                    *slot = compare_frame_fused(
                        ref_frames[f],
                        cand_frames[f],
                        &mut prev_fb,
                        &mut prev_luma,
                        f as u32,
                    );
                }
            });
        }
    });
    results
}

/// Single-pass fused frame comparison for `lockstep()` (`0 ULP` bit-exact):
/// evaluates `ssim_floored(ref, cand)` (with flat-frame gate), `luma_mae(ref, cand)`,
/// `diff_frame(ref, cand)`, `ref_in_motion(prev_ref, ref)`, and `ssim_floored(prev_ref, ref)`
/// (reusing `prev_ref_luma`) in one scan over the framebuffers.
pub(crate) fn compare_frame_fused(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
    prev_ref_fb: &mut [u32; GBA_PIXELS],
    prev_ref_luma: &mut [f32; GBA_PIXELS],
    frame: u32,
) -> FrameCompareResult {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::video_simd::has_avx512() {
            // SAFETY: AVX-512F+BW+VL runtime-checked above.
            return unsafe {
                crate::video_simd::compare_frame_fused_avx512(
                    ref_fb,
                    cand_fb,
                    prev_ref_fb,
                    prev_ref_luma,
                    frame,
                )
            };
        }
        if crate::video_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe {
                crate::video_simd::compare_frame_fused_avx2(
                    ref_fb,
                    cand_fb,
                    prev_ref_fb,
                    prev_ref_luma,
                    frame,
                )
            };
        }
    }
    compare_frame_fused_scalar(ref_fb, cand_fb, prev_ref_fb, prev_ref_luma, frame)
}

/// Portable safe-Rust single-pass fused frame comparator (`0 ULP` bit-exact).
pub(crate) fn compare_frame_fused_scalar(
    ref_fb: &[u32; GBA_PIXELS],
    cand_fb: &[u32; GBA_PIXELS],
    prev_ref_fb: &mut [u32; GBA_PIXELS],
    prev_ref_luma: &mut [f32; GBA_PIXELS],
    frame: u32,
) -> FrameCompareResult {
    let in_motion = frame == 0 || ref_in_motion_scalar(prev_ref_fb, ref_fb);
    let compute_ref_ssim = frame > 0 && in_motion;
    let update_prev = frame == 0 || in_motion;

    let c1 = (0.01 * 255.0f32).powi(2);
    let c2 = (0.03 * 255.0f32).powi(2);
    let n = (SSIM_FLOORED_BLOCK * SSIM_FLOORED_BLOCK) as f32;
    let n_total = (SSIM_BLOCKS_X * SSIM_BLOCKS_Y) as f32;

    let mut r_row = [0.0f32; GBA_W];
    let mut c_row = [0.0f32; GBA_W];
    let mut sum_defect_rc = 0.0f32;
    let mut sum_defect_rr = 0.0f32;
    let mut mae_acc = 0.0f32;
    let mut raw_diff = 0usize;
    let cand0 = cand_fb[0];
    let ref0 = ref_fb[0];
    let mut cand_match = 0usize;
    let mut ref_match = 0usize;

    for by in 0..SSIM_BLOCKS_Y {
        let mut s_r = [0.0f32; SSIM_BLOCKS_X];
        let mut s_c = [0.0f32; SSIM_BLOCKS_X];
        let mut ss_r = [0.0f32; SSIM_BLOCKS_X];
        let mut ss_c = [0.0f32; SSIM_BLOCKS_X];
        let mut sxy = [0.0f32; SSIM_BLOCKS_X];

        let mut rr_s_r = [0.0f32; SSIM_BLOCKS_X];
        let mut rr_s_c = [0.0f32; SSIM_BLOCKS_X];
        let mut rr_ss_r = [0.0f32; SSIM_BLOCKS_X];
        let mut rr_ss_c = [0.0f32; SSIM_BLOCKS_X];
        let mut rr_sxy = [0.0f32; SSIM_BLOCKS_X];

        let y0 = by * SSIM_FLOORED_BLOCK;
        for dy in 0..SSIM_FLOORED_BLOCK {
            let row_start = (y0 + dy) * GBA_W;
            let r_src: &[u32; GBA_W] = ref_fb[row_start..row_start + GBA_W].try_into().unwrap();
            let c_src: &[u32; GBA_W] = cand_fb[row_start..row_start + GBA_W].try_into().unwrap();
            fill_luma_row(r_src, &mut r_row);
            fill_luma_row(c_src, &mut c_row);

            for x in 0..GBA_W {
                let rp = r_src[x];
                let cp = c_src[x];
                if cp == cand0 {
                    cand_match += 1;
                }
                if rp == ref0 {
                    ref_match += 1;
                }
                if ((rp ^ cp) & 0x00F8_F8F8) != 0 {
                    raw_diff += 1;
                    mae_acc += (r_row[x] - c_row[x]).abs();
                }
            }

            for bx in 0..SSIM_BLOCKS_X {
                let x0 = bx * SSIM_FLOORED_BLOCK;
                let (mut ar, mut ac, mut arr, mut acc, mut arc) =
                    (s_r[bx], s_c[bx], ss_r[bx], ss_c[bx], sxy[bx]);
                for dx in 0..SSIM_FLOORED_BLOCK {
                    let rv = r_row[x0 + dx];
                    let cv = c_row[x0 + dx];
                    ar += rv;
                    ac += cv;
                    arr += rv * rv;
                    acc += cv * cv;
                    arc += rv * cv;
                }
                s_r[bx] = ar;
                s_c[bx] = ac;
                ss_r[bx] = arr;
                ss_c[bx] = acc;
                sxy[bx] = arc;
            }

            if compute_ref_ssim {
                let prev_row = &prev_ref_luma[row_start..row_start + GBA_W];
                for bx in 0..SSIM_BLOCKS_X {
                    let x0 = bx * SSIM_FLOORED_BLOCK;
                    let (mut ar, mut ac, mut arr, mut acc, mut arc) =
                        (rr_s_r[bx], rr_s_c[bx], rr_ss_r[bx], rr_ss_c[bx], rr_sxy[bx]);
                    for dx in 0..SSIM_FLOORED_BLOCK {
                        let pv = prev_row[x0 + dx];
                        let rv = r_row[x0 + dx];
                        ar += pv;
                        ac += rv;
                        arr += pv * pv;
                        acc += rv * rv;
                        arc += pv * rv;
                    }
                    rr_s_r[bx] = ar;
                    rr_s_c[bx] = ac;
                    rr_ss_r[bx] = arr;
                    rr_ss_c[bx] = acc;
                    rr_sxy[bx] = arc;
                }
            }

            if update_prev {
                prev_ref_luma[row_start..row_start + GBA_W].copy_from_slice(&r_row);
                prev_ref_fb[row_start..row_start + GBA_W].copy_from_slice(r_src);
            }
        }

        let finish = |s_r: &[f32; SSIM_BLOCKS_X],
                      s_c: &[f32; SSIM_BLOCKS_X],
                      ss_r: &[f32; SSIM_BLOCKS_X],
                      ss_c: &[f32; SSIM_BLOCKS_X],
                      sxy: &[f32; SSIM_BLOCKS_X],
                      sum_defect: &mut f32| {
            for bx in 0..SSIM_BLOCKS_X {
                let mu_r = s_r[bx] / n;
                let mu_c = s_c[bx] / n;
                let var_r = (ss_r[bx] / n - mu_r * mu_r).max(0.0);
                let var_c = (ss_c[bx] / n - mu_c * mu_c).max(0.0);
                let cov = sxy[bx] / n - mu_r * mu_c;
                let l = (2.0 * mu_r * mu_c + c1) / (mu_r * mu_r + mu_c * mu_c + c1);
                let cs = (2.0 * cov + c2) / (var_r + var_c + c2);
                let block_ssim = (l * cs).clamp(0.0, 1.0);
                let block_defect = 1.0 - block_ssim;
                if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {
                    *sum_defect += block_defect;
                }
            }
        };
        finish(&s_r, &s_c, &ss_r, &ss_c, &sxy, &mut sum_defect_rc);
        if compute_ref_ssim {
            finish(&rr_s_r, &rr_s_c, &rr_ss_r, &rr_ss_c, &rr_sxy, &mut sum_defect_rr);
        }
    }

    let mut ssim_defect = (sum_defect_rc / n_total).clamp(0.0, 1.0);
    let cand_flat = cand_match as f64 / GBA_PIXELS as f64 >= crate::FLAT_FRAME_THRESHOLD;
    let ref_flat = ref_match as f64 / GBA_PIXELS as f64 >= crate::FLAT_FRAME_THRESHOLD;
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

/// True iff the two framebuffers differ at ALL after 5-bit quantization.
/// Used as the ref-motion gate: "static" ref transitions are excluded
/// from the τ estimator because a p90 driven by mostly-identical frames
/// collapses τ to the floor even when the motion-frame population is
/// perfectly well-defined. Any quant5-visible change counts as motion.
///
/// Simpler than comparing `ssim_floored() > η` and has no free
/// threshold — a transition that's invisible after 5-bit quantization
/// is, by construction, not a transition worth calibrating on.
pub fn ref_in_motion(prev: &[u32; GBA_PIXELS], curr: &[u32; GBA_PIXELS]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::video_simd::has_avx512() {
            // SAFETY: AVX-512F+BW+VL runtime-checked above.
            return unsafe { crate::video_simd::ref_in_motion_avx512(prev, curr) };
        }
        if crate::video_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe { crate::video_simd::ref_in_motion_avx2(prev, curr) };
        }
    }
    ref_in_motion_scalar(prev, curr)
}

pub(crate) fn ref_in_motion_scalar(prev: &[u32; GBA_PIXELS], curr: &[u32; GBA_PIXELS]) -> bool {
    for i in 0..GBA_PIXELS {
        if crate::quant5(prev[i]) != crate::quant5(curr[i]) {
            return true;
        }
    }
    false
}

// ─────────────────────────────────────────────────────────────────────────
// τ calibration
// ─────────────────────────────────────────────────────────────────────────

/// Lower bound on τ. Frame-level defect below this is treated as
/// "within reference noise" regardless of how static the replay is —
/// catches candidates with 5-bit-quant-surviving luma drift on
/// near-static replays where p90(ref-ref defect) collapses to ~0.
///
pub const TAU_MIN: f32 = 0.005;

/// Upper bound on τ. High-motion replays should not buy unbounded
/// forgiveness — a black-screen candidate on a rhythm game with heavy
/// motion has a legitimate structural defect even if ref-to-ref
/// defect runs high. Caps the "the reference moves a lot, so the
/// candidate gets forgiven a lot" compensation.
///
pub const TAU_MAX: f32 = 0.35;

/// Percentile of the motion-gated ref-to-ref `ssim_floored` distribution
/// used as the adaptive τ. 90 matches the pixel-diff pipeline's
/// percentile so the "exclude top 10% scene cuts" rationale carries over.
pub const TAU_PERCENTILE: f32 = 0.90;

/// Shape parameter of the per-frame sigmoid. Kept at 4 from the
/// pixel-diff era — frame_score(0.5τ) ≈ 0.94, frame_score(τ) = 0.5,
/// frame_score(2τ) ≈ 0.06, so the "fraction of frames close enough"
/// reading carries over unchanged.
pub const SHARPNESS: i32 = 4;

/// Tight τ for end-state scoring (verdict-screen ROMs). Deliberately
/// set well below the noise a structural metric can produce on any
/// visible text/digit difference — at 1e-4 with SHARPNESS=4, an
/// `ssim_floored` defect of even ~0.001 (a single wrong glyph pixel)
/// gives D/τ ≈ 10 and collapses the score to effectively zero. A
/// bit-exact verdict framebuffer still scores 1 (D=0). This is the
/// "essentially exact pixel match" rule — anything short of
/// bit-identical on a PASS/FAIL grid is a fail.
pub const ENDSTATE_TAU: f32 = 1.0e-4;

/// Clamp the adaptive τ from a motion-gated ref-to-ref `ssim_floored`
/// series. Equivalent to `delta_threshold_clamped` in the old pixel-
/// diff world, but in structural-defect units. `defects` is mutated
/// (sorted).
pub fn defect_threshold_clamped(defects: &mut [f32]) -> f32 {
    if defects.is_empty() {
        return TAU_MIN;
    }
    defects.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((defects.len() as f32) * TAU_PERCENTILE) as usize;
    let idx = idx.min(defects.len() - 1);
    defects[idx].clamp(TAU_MIN, TAU_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_pixel_luma_formula(px: u32) -> f32 {
        let r8 = (px & 0xFF) as u8;
        let g8 = ((px >> 8) & 0xFF) as u8;
        let b8 = ((px >> 16) & 0xFF) as u8;
        let r = expand5(r8 >> 3) as f32;
        let g = expand5(g8 >> 3) as f32;
        let b = expand5(b8 >> 3) as f32;
        0.299 * r + 0.587 * g + 0.114 * b
    }

    fn ref_gradient_magnitude(luma: &[f32; GBA_PIXELS]) -> Vec<f32> {
        let w = GBA_W as isize;
        let h = GBA_H as isize;
        let at = |x: isize, y: isize| -> f32 {
            let xc = x.clamp(0, w - 1) as usize;
            let yc = y.clamp(0, h - 1) as usize;
            luma[yc * GBA_W + xc]
        };
        let mut out = vec![0.0f32; GBA_PIXELS];
        for y in 0..h {
            for x in 0..w {
                let gx = (at(x + 1, y - 1) - at(x - 1, y - 1)
                    + at(x + 1, y) - at(x - 1, y)
                    + at(x + 1, y + 1) - at(x - 1, y + 1))
                    / 3.0;
                let gy = (at(x - 1, y + 1) - at(x - 1, y - 1)
                    + at(x, y + 1) - at(x, y - 1)
                    + at(x + 1, y + 1) - at(x + 1, y - 1))
                    / 3.0;
                out[(y as usize) * GBA_W + (x as usize)] = (gx * gx + gy * gy).sqrt();
            }
        }
        out
    }

    #[test]
    fn luma_lut_and_row_match_exact_formula() {
        for c in 0u32..32 {
            assert_eq!(LUMA_R[c as usize].to_bits(), (0.299f32 * expand5(c as u8) as f32).to_bits());
            assert_eq!(LUMA_G[c as usize].to_bits(), (0.587f32 * expand5(c as u8) as f32).to_bits());
            assert_eq!(LUMA_B[c as usize].to_bits(), (0.114f32 * expand5(c as u8) as f32).to_bits());
        }
        let mut row_px = [0u32; GBA_W];
        for (i, slot) in row_px.iter_mut().enumerate() {
            let r = ((i * 7) & 0xFF) as u32;
            let g = ((i * 13) & 0xFF) as u32;
            let b = ((i * 29) & 0xFF) as u32;
            let a = ((i * 53) & 0xFF) as u32;
            *slot = (a << 24) | (b << 16) | (g << 8) | r;
        }
        let mut row_luma = [0.0f32; GBA_W];
        fill_luma_row(&row_px, &mut row_luma);
        for i in 0..GBA_W {
            let expected = ref_pixel_luma_formula(row_px[i]);
            assert_eq!(pixel_luma(row_px[i]).to_bits(), expected.to_bits());
            assert_eq!(row_luma[i].to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn ssim_and_mae_edge_cases() {
        let black = Box::new([0u32; GBA_PIXELS]);
        let black_alpha = Box::new([0xFF00_0000u32; GBA_PIXELS]);
        let white = Box::new([0xFFFF_FFFFu32; GBA_PIXELS]);
        let mut low_bits_only = Box::new([0x0080_4020u32; GBA_PIXELS]);
        let mut low_bits_alt = low_bits_only.clone();
        for (i, px) in low_bits_alt.iter_mut().enumerate() {
            let low = ((i as u32) & 7) | (((i as u32 * 3) & 7) << 8) | (((i as u32 * 5) & 7) << 16);
            *px = (*px & 0x00F8_F8F8) | low | 0xAB00_0000;
        }
        low_bits_only[0] |= 0x1200_0000;

        assert_eq!(ssim_floored(&black, &black_alpha), 0.0);
        assert_eq!(luma_mae(&black, &black_alpha), 0.0);
        assert_eq!(gmsd(&black, &black_alpha), 0.0);

        // Quant5 invariance: bottom 3 bits per channel and alpha must not affect metrics.
        assert_eq!(ssim_floored(&low_bits_only, &low_bits_alt), 0.0);
        assert_eq!(luma_mae(&low_bits_only, &low_bits_alt), 0.0);
        assert_eq!(gmsd(&low_bits_only, &low_bits_alt), 0.0);

        // Full white vs full black: MAE = 255.0 exact, SSIM defect near 1.0.
        assert_eq!(luma_mae(&white, &black), 255.0);
        assert!((ssim_floored(&white, &black) - 0.99990076).abs() < 1e-6);

        // Perceptual floor gate (0.15):
        // - Sub-floor shift (luma 132 vs 165 -> block_defect ~0.025 < 0.15) contributes 0.
        let mut sub_floor = Box::new([0x0080_8080u32; GBA_PIXELS]);
        let ref_mid = sub_floor.clone();
        for dy in 0..10 {
            for dx in 0..10 {
                sub_floor[dy * GBA_W + dx] = 0x00A0_A0A0;
            }
        }
        assert_eq!(ssim_floored(&ref_mid, &sub_floor), 0.0);
        assert_eq!(ssim_floored_scalar(&ref_mid, &sub_floor), 0.0);

        // - Above-floor moderate shift (luma 66 vs 198 -> block_defect ~0.40 in [0.15, 0.50))
        //   must contribute ~0.40 / 384.
        let mut mod_block = Box::new([0x0040_4040u32; GBA_PIXELS]);
        let ref_dark = mod_block.clone();
        for dy in 0..10 {
            for dx in 0..10 {
                mod_block[dy * GBA_W + dx] = 0x00C0_C0C0;
            }
        }
        let s_mod = ssim_floored(&ref_dark, &mod_block);
        assert_eq!(s_mod.to_bits(), ssim_floored_scalar(&ref_dark, &mod_block).to_bits());
        assert!(s_mod > 0.0009 && s_mod < 0.0012, "unexpected moderate-block ssim defect: {s_mod}");

        // Single-block full inversion (1/384 of frame) contributes ~1/384.
        let mut one_block = black.clone();
        for dy in 0..10 {
            for dx in 0..10 {
                one_block[dy * GBA_W + dx] = 0x00FF_FFFF;
            }
        }
        let s = ssim_floored(&one_block, &black);
        assert_eq!(s.to_bits(), ssim_floored_scalar(&one_block, &black).to_bits());
        assert!(s > 0.002 && s < 0.003, "unexpected single-block ssim defect: {s}");
    }

    #[test]
    fn gmsd_matches_clamped_reference_including_corners_and_borders() {
        let mut a = Box::new([0u32; GBA_PIXELS]);
        let mut b = Box::new([0u32; GBA_PIXELS]);
        // Exercise all four corners, borders, and interior rows across all ring slots (y % 3).
        a[0] = 0x00FF_FFFF;
        a[GBA_W - 1] = 0x00F8_8040;
        a[(GBA_H - 1) * GBA_W] = 0x0040_F880;
        a[GBA_H * GBA_W - 1] = 0x0080_40F8;
        for y in 0..GBA_H {
            for x in 0..GBA_W {
                let idx = y * GBA_W + x;
                let base = (((x * 11 + y * 17) & 0xF8) as u32)
                    | ((((x * 5 + y * 23) & 0xF8) as u32) << 8)
                    | ((((x * 19 + y * 3) & 0xF8) as u32) << 16);
                if a[idx] == 0 {
                    a[idx] = base;
                }
                b[idx] = if (x + y) % 13 == 0 { base ^ 0x0038_7018 } else { base };
            }
        }

        let mut la = [0.0f32; GBA_PIXELS];
        let mut lb = [0.0f32; GBA_PIXELS];
        for i in 0..GBA_PIXELS {
            la[i] = ref_pixel_luma_formula(a[i]);
            lb[i] = ref_pixel_luma_formula(b[i]);
        }
        let gr = ref_gradient_magnitude(&la);
        let gc = ref_gradient_magnitude(&lb);
        let n = GBA_PIXELS as f32;
        let mut gms_ref = vec![0.0f32; GBA_PIXELS];
        let mut mean = 0.0f32;
        for i in 0..GBA_PIXELS {
            let v = (2.0 * gr[i] * gc[i] + GMSD_T) / (gr[i] * gr[i] + gc[i] * gc[i] + GMSD_T);
            gms_ref[i] = v;
            mean += v;
        }
        mean /= n;
        let var: f32 = gms_ref.iter().map(|&v| (v - mean) * (v - mean)).sum();
        let expected = (var / n).sqrt();

        let got = gmsd(&a, &b);
        assert_eq!(got.to_bits(), expected.to_bits(), "gmsd bit mismatch: {got} vs {expected}");
        assert_eq!(gmsd_scalar(&a, &b).to_bits(), expected.to_bits(), "gmsd_scalar bit mismatch");
        assert!(got > 0.01);
    }

    #[test]
    fn simd_and_parallel_video_match_scalar_bit_exact() {
        let mut frames_r: Vec<Box<[u32; GBA_PIXELS]>> = Vec::new();
        let mut frames_c: Vec<Box<[u32; GBA_PIXELS]>> = Vec::new();
        for f in 0u32..8 {
            let mut r = Box::new([0u32; GBA_PIXELS]);
            let mut c = Box::new([0u32; GBA_PIXELS]);
            if f == 2 {
                // Static frame: quant5-identical to f == 1 with differing low bits & alpha.
                for i in 0..GBA_PIXELS {
                    let prev: u32 = frames_r[1][i];
                    r[i] = (prev & 0x00F8_F8F8) | 0xA503_0507;
                    c[i] = r[i];
                }
            } else if f == 5 {
                // Flat candidate vs non-flat reference -> blank-frame gate defect = 1.0.
                for i in 0..GBA_PIXELS {
                    r[i] = (((i * 13) & 0xF8) as u32) | ((((i * 7) & 0xF8) as u32) << 8);
                }
                c.fill(0x0010_2030);
            } else {
                for i in 0..GBA_PIXELS {
                    let px = (((i * 7 + f as usize * 19) & 0xFF) as u32)
                        | ((((i * 11 + f as usize * 23) & 0xFF) as u32) << 8)
                        | ((((i * 17 + f as usize * 29) & 0xFF) as u32) << 16)
                        | ((((i * 31) & 0xFF) as u32) << 24);
                    r[i] = px;
                    c[i] = if i % 29 == 0 { px ^ 0x0018_3008 } else { px };
                }
            }
            frames_r.push(r);
            frames_c.push(c);
        }

        // Verify scalar == AVX2 == AVX-512 bit-for-bit on every standalone kernel.
        for f in 0..frames_r.len() {
            let rf = &frames_r[f];
            let cf = &frames_c[f];
            let s_sc = ssim_floored_scalar(rf, cf);
            let m_sc = luma_mae_scalar(rf, cf);
            let g_sc = gmsd_scalar(rf, cf);
            let mot_sc = ref_in_motion_scalar(rf, cf);
            assert_eq!(ssim_floored(rf, cf).to_bits(), s_sc.to_bits());
            assert_eq!(luma_mae(rf, cf).to_bits(), m_sc.to_bits());
            assert_eq!(gmsd(rf, cf).to_bits(), g_sc.to_bits());
            assert_eq!(ref_in_motion(rf, cf), mot_sc);

            #[cfg(target_arch = "x86_64")]
            {
                if crate::video_simd::has_avx2() {
                    unsafe {
                        assert_eq!(crate::video_simd::ssim_floored_avx2(rf, cf).to_bits(), s_sc.to_bits());
                        assert_eq!(crate::video_simd::luma_mae_avx2(rf, cf).to_bits(), m_sc.to_bits());
                        assert_eq!(crate::video_simd::gmsd_avx2(rf, cf).to_bits(), g_sc.to_bits());
                        assert_eq!(crate::video_simd::ref_in_motion_avx2(rf, cf), mot_sc);
                    }
                }
                if crate::video_simd::has_avx512() {
                    unsafe {
                        assert_eq!(crate::video_simd::ssim_floored_avx512(rf, cf).to_bits(), s_sc.to_bits());
                        assert_eq!(crate::video_simd::luma_mae_avx512(rf, cf).to_bits(), m_sc.to_bits());
                        assert_eq!(crate::video_simd::gmsd_avx512(rf, cf).to_bits(), g_sc.to_bits());
                        assert_eq!(crate::video_simd::ref_in_motion_avx512(rf, cf), mot_sc);
                    }
                }
            }
        }

        // Verify fused scalar vs fused dispatch vs multi-thread parallel (1T & 4T) bit-exact.
        let r_refs: Vec<&[u32; GBA_PIXELS]> = frames_r.iter().map(|b| &**b).collect();
        let c_refs: Vec<&[u32; GBA_PIXELS]> = frames_c.iter().map(|b| &**b).collect();
        let seq_1t = compare_frames_parallel(&r_refs, &c_refs, 1);
        let par_4t = compare_frames_parallel(&r_refs, &c_refs, 4);

        let mut prev_fb_sc: Box<[u32; GBA_PIXELS]> = vec![0u32; GBA_PIXELS].into_boxed_slice().try_into().unwrap();
        let mut prev_luma_sc: Box<[f32; GBA_PIXELS]> = vec![0.0f32; GBA_PIXELS].into_boxed_slice().try_into().unwrap();
        for f in 0..r_refs.len() {
            let sc = compare_frame_fused_scalar(r_refs[f], c_refs[f], &mut prev_fb_sc, &mut prev_luma_sc, f as u32);
            for got in [seq_1t[f], par_4t[f]] {
                assert_eq!(got.ssim_defect.to_bits(), sc.ssim_defect.to_bits(), "frame {f} ssim");
                assert_eq!(got.luma_mae.to_bits(), sc.luma_mae.to_bits(), "frame {f} mae");
                assert_eq!(got.raw_diff, sc.raw_diff, "frame {f} diff");
                assert_eq!(got.in_motion, sc.in_motion, "frame {f} motion");
                assert_eq!(
                    got.ref_ssim_defect.map(f32::to_bits),
                    sc.ref_ssim_defect.map(f32::to_bits),
                    "frame {f} ref_ssim"
                );
            }
        }
        // Frame 2 was static -> in_motion == false, ref_ssim_defect == None.
        assert!(!seq_1t[2].in_motion);
        assert!(seq_1t[2].ref_ssim_defect.is_none());
        // Frame 5 had flat candidate vs non-flat ref -> ssim_defect == 1.0.
        assert_eq!(seq_1t[5].ssim_defect, 1.0);
    }
}
