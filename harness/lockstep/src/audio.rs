//! Audio comparison: per-frame log-mel spectrogram diff with a
//! per-replay sigmoid threshold.
//!
//! Mirrors the video scoring formula (see `CompareResult::frame_score`):
//!
//! 1. For every STFT frame, compute log-mel vectors of reference and
//!    candidate (`LOGMEL_N_MEL` = 40 bins, Hann-windowed, FFT_SIZE =
//!    1024). STFT hop = `audio_rate / 60`, one analysis frame per
//!    emulated frame — independent of drain-boundary jitter so the two
//!    sides always share the same analysis grid.
//! 2. Compute `d(n) = L1(ref_logmel[n], cand_logmel[n])` with **per-frame
//!    mean subtraction (CMN)** — each vector's own mean is removed
//!    before the L1, so a constant gain offset cancels and the metric
//!    measures spectral shape rather than absolute loudness. Loudness
//!    is reported separately as `audio_rms_ratio`.
//! 3. Derive a per-replay τ from the reference's own adjacent-frame L1
//!    diffs (also CMN'd): `τ = quantile(AUDIO_QUANTILE, {L1(ref[n],
//!    ref[n-1])})`, silent-silent frame pairs excluded.
//! 4. Per-frame score:
//!    `score(d, τ) = 1 / (1 + (d/τ)^AUDIO_SHARPNESS)` — same shape as
//!    the video sigmoid.
//! 5. Mean over active frames (frames where at least one side is
//!    non-silent). All-silent replays return `None`.

use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};

// ── Log-mel analysis constants ──────────────────────────────────────────

/// FFT size. Covers one 60-Hz frame at 32 768 Hz (~547 samples) with
/// some headroom; power of two for FFT efficiency.
pub const LOGMEL_FFT_SIZE: usize = 1024;

/// Number of mel bins. 40 is standard for speech/music analysis and
/// gives a per-frame L1 diff in a comfortable numerical range.
pub const LOGMEL_N_MEL: usize = 40;

/// Low edge of the mel filterbank. Below ~80 Hz there's mostly DC
/// leakage / DMA hum rather than musical content.
pub const LOGMEL_F_MIN: f64 = 80.0;

/// High edge cap. Clamped by Nyquist when the audio rate is lower.
pub const LOGMEL_F_MAX_CAP: f64 = 8000.0;

/// Added inside `log(·)` to avoid `log(0)` on silent frames.
pub const LOGMEL_EPS: f64 = 1e-10;

// ── Scoring constants ───────────────────────────────────────────────────

/// Quantile of the reference's adjacent-frame L1 diffs used as τ.
/// 0.90 mirrors the video side (`TAU_PERCENTILE`).
pub const AUDIO_QUANTILE: f64 = 0.90;

/// Floor applied under the per-replay τ. Keeps very-quiet reference
/// audio (sparse chiptune, near-silent ambience) from collapsing τ
/// toward zero and demanding bit-exactness from candidates.
pub const AUDIO_DELTA_FLOOR: f64 = 25.0;

/// Sigmoid sharpness. Same value the video scorer uses — d = τ/2 → 0.94,
/// d = τ → 0.50, d = 2·τ → 0.06.
pub const AUDIO_SHARPNESS: i32 = 4;

/// Per-STFT-frame RMS below which the analysis frame is treated as
/// silent. Same scale as the existing `SILENCE_RMS` in `lib.rs` — ~-50
/// dB in i16 space, well below the GBA APU noise floor.
pub const LOGMEL_SILENCE_RMS: f64 = 100.0;

/// Per-STFT-frame RMS below which a frame has no usable signal — the
/// i16 buffer is essentially flat zero and the log-mel vector is pure
/// floor. Short-circuits the CMN shape comparison so a null-vs-non-null
/// pair scores zero directly instead of accidentally getting partial
/// credit for matching the flat-zero shape. Set well below
/// `LOGMEL_SILENCE_RMS` so quiet-but-non-null candidates take the CMN path.
pub const LOGMEL_NULL_RMS: f64 = 2.0;

// ── Legacy envelope metric (kept for the RMS-ratio timeline) ────────────

/// RMS of an interleaved i16 stereo buffer (left channel only).
pub fn rms_stereo_left(buf: &[i16]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::audio_simd::has_avx512() {
            // SAFETY: AVX-512F+DQ+VL runtime-checked above.
            return unsafe { crate::audio_simd::rms_stereo_left_avx512(buf) };
        }
        if crate::audio_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            return unsafe { crate::audio_simd::rms_stereo_left_avx2(buf) };
        }
    }
    rms_stereo_left_scalar(buf)
}

fn rms_stereo_left_scalar(buf: &[i16]) -> f64 {
    if buf.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut n = 0u32;
    for chunk in buf.chunks(2) {
        let s = chunk[0] as f64;
        sum += s * s;
        n += 1;
    }
    (sum / n as f64).sqrt()
}

// ── Log-mel pipeline ────────────────────────────────────────────────────

/// Sparse representation of one triangular mel band's non-zero weights.
/// Storing only bins with `w > 0.0` skips ~97.7% of the dense `[40][513]`
/// filterbank at 32,768 Hz (`0 ULP` exact: `0.0 * p == +0.0` and `e + 0.0 == e`
/// for all finite `p >= 0.0`, `e >= 0.0`).
struct SparseMelBand {
    k_start: usize,
    w_offset: usize,
    len: usize,
}

/// Precomputed per-replay analysis bits: FFT plan, Hann window, sparse mel
/// filterbank. Share one instance across every frame of a single comparison;
/// building it touches `FftPlanner` which is not free.
pub struct LogMelContext {
    audio_rate: u32,
    fft: Arc<dyn Fft<f64>>,
    window: [f64; LOGMEL_FFT_SIZE],
    /// Contiguous non-zero mel weights referenced by `bands`.
    sparse_weights: Vec<f64>,
    bands: [SparseMelBand; LOGMEL_N_MEL],
    /// Exclusive upper bound on FFT bins touched by any mel band (`<= LOGMEL_FFT_SIZE/2 + 1`).
    n_power_bins: usize,
    hop: usize,
}

impl LogMelContext {
    pub fn new(audio_rate: u32) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(LOGMEL_FFT_SIZE);
        let window = hann_window();
        let (sparse_weights, bands, n_power_bins) = mel_filterbank_sparse(audio_rate);
        let hop = (audio_rate as usize / 60).max(1);
        Self {
            audio_rate,
            fft,
            window,
            sparse_weights,
            bands,
            n_power_bins,
            hop,
        }
    }

    pub fn audio_rate(&self) -> u32 {
        self.audio_rate
    }

    pub fn hop(&self) -> usize {
        self.hop
    }
}

/// One analysis frame's log-mel vector.
pub type LogMelFrame = [f64; LOGMEL_N_MEL];

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

fn hann_window() -> [f64; LOGMEL_FFT_SIZE] {
    let mut win = [0.0f64; LOGMEL_FFT_SIZE];
    let denom = LOGMEL_FFT_SIZE as f64 - 1.0;
    for (i, slot) in win.iter_mut().enumerate() {
        *slot = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos();
    }
    win
}

fn mel_filterbank_sparse(audio_rate: u32) -> (Vec<f64>, [SparseMelBand; LOGMEL_N_MEL], usize) {
    let n_bins = LOGMEL_FFT_SIZE / 2 + 1;
    let fmax = (audio_rate as f64 / 2.0).min(LOGMEL_F_MAX_CAP);
    let mel_min = hz_to_mel(LOGMEL_F_MIN);
    let mel_max = hz_to_mel(fmax);
    let mut boundaries = [0.0f64; LOGMEL_N_MEL + 2];
    for (i, slot) in boundaries.iter_mut().enumerate() {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / (LOGMEL_N_MEL as f64 + 1.0);
        let hz = mel_to_hz(m);
        *slot = hz * LOGMEL_FFT_SIZE as f64 / audio_rate as f64;
    }

    let mut sparse_weights = Vec::with_capacity(n_bins * 2);
    let mut bands = std::array::from_fn(|_| SparseMelBand {
        k_start: 0,
        w_offset: 0,
        len: 0,
    });
    let mut n_power_bins = 0usize;

    for f in 0..LOGMEL_N_MEL {
        let lo = boundaries[f];
        let mid = boundaries[f + 1];
        let hi = boundaries[f + 2];
        let w_offset = sparse_weights.len();
        let mut first_nz: Option<usize> = None;
        let mut last_nz = 0usize;
        for k in 0..n_bins {
            let kf = k as f64;
            let w = if kf <= lo || kf >= hi {
                0.0
            } else if kf <= mid {
                (kf - lo) / (mid - lo).max(1e-9)
            } else {
                (hi - kf) / (hi - mid).max(1e-9)
            };
            if w != 0.0 {
                if first_nz.is_none() {
                    first_nz = Some(k);
                }
                last_nz = k;
                sparse_weights.push(w);
            }
        }
        if let Some(k_start) = first_nz {
            let len = last_nz - k_start + 1;
            debug_assert_eq!(sparse_weights.len() - w_offset, len);
            bands[f] = SparseMelBand { k_start, w_offset, len };
            n_power_bins = n_power_bins.max(last_nz + 1);
        }
    }
    (sparse_weights, bands, n_power_bins)
}

/// Compute one STFT frame's log-mel vector from a windowed complex buffer,
/// reusing `fft_scratch` and computing bin power `norm_sqr()` once per active bin.
fn compute_logmel_from_fft_buf(
    ctx: &LogMelContext,
    fft_buf: &mut [Complex<f64>; LOGMEL_FFT_SIZE],
    fft_scratch: &mut [Complex<f64>],
) -> LogMelFrame {
    ctx.fft.process_with_scratch(fft_buf, fft_scratch);

    let mut power = [0.0f64; LOGMEL_FFT_SIZE / 2 + 1];
    let n_power = ctx.n_power_bins;
    #[cfg(target_arch = "x86_64")]
    {
        if crate::audio_simd::has_avx512() {
            // SAFETY: AVX-512F+DQ+VL runtime-checked above.
            unsafe { crate::audio_simd::power_spectrum_avx512(fft_buf, n_power, &mut power) };
        } else if crate::audio_simd::has_avx2() {
            // SAFETY: AVX2 runtime-checked above.
            unsafe { crate::audio_simd::power_spectrum_avx2(fft_buf, n_power, &mut power) };
        } else {
            for k in 0..n_power {
                power[k] = fft_buf[k].norm_sqr();
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for k in 0..n_power {
        power[k] = fft_buf[k].norm_sqr();
    }

    let mut out = [0.0f64; LOGMEL_N_MEL];
    for (i, band) in ctx.bands.iter().enumerate() {
        let mut e = 0.0;
        let weights = &ctx.sparse_weights[band.w_offset..band.w_offset + band.len];
        let bins = &power[band.k_start..band.k_start + band.len];
        for (&w, &p) in weights.iter().zip(bins.iter()) {
            e += w * p;
        }
        out[i] = (e + LOGMEL_EPS).ln();
    }
    out
}

/// Per-analysis-frame flags derived from the raw i16 RMS of each STFT
/// window. Two thresholds, not one:
///
/// * `silent` (RMS < `LOGMEL_SILENCE_RMS`) — "quiet enough to ignore
///   for τ derivation and silent-silent pair skipping." ~-50 dB FS.
/// * `null`   (RMS < `LOGMEL_NULL_RMS`)   — "no signal at all." Only
///   the CMN short-circuit in `score_logmel` consults this.
#[derive(Clone, Copy, Debug)]
pub struct FrameFlags {
    pub silent: bool,
    pub null: bool,
}

/// Compute a log-mel spectrogram over the fixed STFT grid (hop =
/// `audio_rate/60`, window = `LOGMEL_FFT_SIZE`). Also returns a parallel
/// `FrameFlags` per analysis frame — `silent` feeds τ derivation and
/// silent-silent pair exclusion; `null` feeds the CMN short-circuit in
/// `score_logmel`.
///
/// Short buffers produce fewer analysis frames. The last partial window
/// is dropped rather than zero-padded to avoid biasing the distribution
/// toward quiet values at the tail.
pub fn log_mel_spectrogram(
    ctx: &LogMelContext,
    stereo_i16: &[i16],
) -> (Vec<LogMelFrame>, Vec<FrameFlags>) {
    // Match `stereo_i16.chunks(2)` count (includes a trailing lone left sample if odd).
    let n_left = stereo_i16.len().div_ceil(2);
    let hop = ctx.hop;
    let win = LOGMEL_FFT_SIZE;
    if n_left < win {
        return (Vec::new(), Vec::new());
    }
    let n_frames = 1 + (n_left - win) / hop;
    let mut spec = Vec::with_capacity(n_frames);
    let mut flags = Vec::with_capacity(n_frames);
    let mut fft_buf = [Complex { re: 0.0, im: 0.0 }; LOGMEL_FFT_SIZE];
    let mut fft_scratch =
        vec![Complex { re: 0.0, im: 0.0 }; ctx.fft.get_inplace_scratch_len()];

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::audio_simd::has_avx512();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && crate::audio_simd::has_avx2();

    for f in 0..n_frames {
        let start = f * hop;
        let rms = {
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx512 {
                    // SAFETY: AVX-512F+DQ+VL checked above; `start + win <= n_left`.
                    unsafe {
                        crate::audio_simd::rms_and_window_avx512(
                            stereo_i16,
                            start,
                            &ctx.window,
                            &mut fft_buf,
                        )
                    }
                } else if use_avx2 {
                    // SAFETY: AVX2 checked above; `start + win <= n_left`.
                    unsafe {
                        crate::audio_simd::rms_and_window_avx2(
                            stereo_i16,
                            start,
                            &ctx.window,
                            &mut fft_buf,
                        )
                    }
                } else {
                    let mut sum_sq = 0.0f64;
                    for i in 0..win {
                        let s = stereo_i16[2 * (start + i)] as f64;
                        sum_sq += s * s;
                        fft_buf[i] = Complex { re: s * ctx.window[i], im: 0.0 };
                    }
                    (sum_sq / win as f64).sqrt()
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut sum_sq = 0.0f64;
                for i in 0..win {
                    let s = stereo_i16[2 * (start + i)] as f64;
                    sum_sq += s * s;
                    fft_buf[i] = Complex { re: s * ctx.window[i], im: 0.0 };
                }
                (sum_sq / win as f64).sqrt()
            }
        };
        flags.push(FrameFlags {
            silent: rms < LOGMEL_SILENCE_RMS,
            null: rms < LOGMEL_NULL_RMS,
        });
        spec.push(compute_logmel_from_fft_buf(ctx, &mut fft_buf, &mut fft_scratch));
    }
    (spec, flags)
}

/// Multi-threaded `log_mel_spectrogram` across `threads` worker threads using
/// `std::thread::scope` (zero external dependencies, `0 ULP` bit-exact to
/// [`log_mel_spectrogram`]).
pub fn log_mel_spectrogram_parallel(
    ctx: &LogMelContext,
    stereo_i16: &[i16],
    threads: usize,
) -> (Vec<LogMelFrame>, Vec<FrameFlags>) {
    let n_left = stereo_i16.len().div_ceil(2);
    let hop = ctx.hop;
    let win = LOGMEL_FFT_SIZE;
    if n_left < win {
        return (Vec::new(), Vec::new());
    }
    let n_frames = 1 + (n_left - win) / hop;
    let nt = threads.clamp(1, n_frames);
    if nt == 1 {
        return log_mel_spectrogram(ctx, stereo_i16);
    }

    let chunk = n_frames.div_ceil(nt);
    let mut spec = vec![[0.0f64; LOGMEL_N_MEL]; n_frames];
    let mut flags = vec![FrameFlags { silent: true, null: true }; n_frames];

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::audio_simd::has_avx512();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && crate::audio_simd::has_avx2();

    std::thread::scope(|s| {
        for (tid, (spec_chunk, flags_chunk)) in
            spec.chunks_mut(chunk).zip(flags.chunks_mut(chunk)).enumerate()
        {
            let f_start = tid * chunk;
            s.spawn(move || {
                let mut fft_buf = [Complex { re: 0.0, im: 0.0 }; LOGMEL_FFT_SIZE];
                let mut fft_scratch =
                    vec![Complex { re: 0.0, im: 0.0 }; ctx.fft.get_inplace_scratch_len()];
                for (offset, (s_slot, fl_slot)) in
                    spec_chunk.iter_mut().zip(flags_chunk.iter_mut()).enumerate()
                {
                    let start = (f_start + offset) * hop;
                    let rms = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if use_avx512 {
                                // SAFETY: AVX-512F+DQ+VL checked above; `start + win <= n_left`.
                                unsafe {
                                    crate::audio_simd::rms_and_window_avx512(
                                        stereo_i16,
                                        start,
                                        &ctx.window,
                                        &mut fft_buf,
                                    )
                                }
                            } else if use_avx2 {
                                // SAFETY: AVX2 checked above; `start + win <= n_left`.
                                unsafe {
                                    crate::audio_simd::rms_and_window_avx2(
                                        stereo_i16,
                                        start,
                                        &ctx.window,
                                        &mut fft_buf,
                                    )
                                }
                            } else {
                                let mut sum_sq = 0.0f64;
                                for i in 0..win {
                                    let sample = stereo_i16[2 * (start + i)] as f64;
                                    sum_sq += sample * sample;
                                    fft_buf[i] = Complex { re: sample * ctx.window[i], im: 0.0 };
                                }
                                (sum_sq / win as f64).sqrt()
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut sum_sq = 0.0f64;
                            for i in 0..win {
                                let sample = stereo_i16[2 * (start + i)] as f64;
                                sum_sq += sample * sample;
                                fft_buf[i] = Complex { re: sample * ctx.window[i], im: 0.0 };
                            }
                            (sum_sq / win as f64).sqrt()
                        }
                    };
                    *fl_slot = FrameFlags {
                        silent: rms < LOGMEL_SILENCE_RMS,
                        null: rms < LOGMEL_NULL_RMS,
                    };
                    *s_slot = compute_logmel_from_fft_buf(ctx, &mut fft_buf, &mut fft_scratch);
                }
            });
        }
    });
    (spec, flags)
}

/// L1 distance between two log-mel vectors, after subtracting each
/// vector's own mean (cepstral mean normalization). Gain-invariant: a
/// constant log-amplitude offset on either side cancels via the mean.
pub fn l1_diff(a: &LogMelFrame, b: &LogMelFrame) -> f64 {
    let n = LOGMEL_N_MEL as f64;
    let a_mean: f64 = a.iter().sum::<f64>() / n;
    let b_mean: f64 = b.iter().sum::<f64>() / n;
    let mean_delta = a_mean - b_mean;
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        s += ((x - y) - mean_delta).abs();
    }
    s
}

/// Adjacent-frame L1 diffs of a reference spectrogram, with
/// silent-silent pairs excluded. Feeds the per-replay τ derivation.
pub fn adjacent_diffs_active(spec: &[LogMelFrame], flags: &[FrameFlags]) -> Vec<f64> {
    if spec.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(spec.len() - 1);
    for n in 1..spec.len() {
        if flags[n].silent && flags[n - 1].silent {
            continue;
        }
        out.push(l1_diff(&spec[n - 1], &spec[n]));
    }
    out
}

/// Linear-interpolated quantile of a slice. Non-destructive — sorts a
/// copy internally.
fn quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = q * (s.len() as f64 - 1.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        s[lo]
    } else {
        let t = idx - lo as f64;
        s[lo] * (1.0 - t) + s[hi] * t
    }
}

/// Per-replay τ: `AUDIO_QUANTILE`-th quantile of the reference's
/// adjacent-frame active-pair L1 diffs. Returns 0.0 if the reference
/// has no active pairs (all silence).
pub fn audio_threshold(spec: &[LogMelFrame], flags: &[FrameFlags]) -> f64 {
    let diffs = adjacent_diffs_active(spec, flags);
    if diffs.is_empty() {
        0.0
    } else {
        quantile(&diffs, AUDIO_QUANTILE).max(AUDIO_DELTA_FLOOR)
    }
}

/// Sigmoid per-frame audio score. Mirrors `CompareResult::frame_score`.
/// `τ ≤ 0` (the all-silent-reference case) returns 1.0 for zero diff
/// and 0.0 otherwise — callers shouldn't invoke the scorer at all in
/// that case, but this keeps the function total.
pub fn frame_score_audio(diff: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return if diff <= 0.0 { 1.0 } else { 0.0 };
    }
    let r = diff / tau;
    1.0 / (1.0 + r.powi(AUDIO_SHARPNESS))
}

/// Result of `score_logmel_detailed`: the scalar mean score plus the
/// per-analysis-frame breakdown.
///
/// `per_frame[i]` is `None` when both sides were silent at analysis
/// frame `i` (excluded from the mean) and `Some(score)` otherwise —
/// including hard-0 values for null mismatches. Length equals the
/// reference spectrogram's frame count, which is ~`n_emulated_frames`
/// but not exactly equal (STFT windowing).
#[derive(Debug, Clone)]
pub struct AudioScore {
    pub mean: f64,
    pub per_frame: Vec<Option<f64>>,
}

/// End-to-end audio score for a (ref, cand) pair against a precomputed
/// reference threshold τ. Convenience wrapper returning just the scalar
/// — callers that also want the per-frame series use
/// `score_logmel_detailed`.
///
/// Returns `None` if the reference has no non-silent analysis frames
/// (nothing meaningful to grade — same semantics as before).
pub fn score_logmel(
    ref_buf: &[i16],
    cand_buf: &[i16],
    audio_rate: u32,
    tau: f64,
) -> Option<f64> {
    score_logmel_detailed(ref_buf, cand_buf, audio_rate, tau).map(|s| s.mean)
}

/// Per-frame audio score series plus the mean. Same scoring logic as
/// `score_logmel`, but emits the full breakdown so consumers can render
/// a per-frame penalty timeline that agrees with the scalar byte-for-byte.
pub fn score_logmel_detailed(
    ref_buf: &[i16],
    cand_buf: &[i16],
    audio_rate: u32,
    tau: f64,
) -> Option<AudioScore> {
    let ctx = LogMelContext::new(audio_rate);
    let (ref_spec, ref_flags) = log_mel_spectrogram(&ctx, ref_buf);
    score_logmel_detailed_with_ref(&ctx, &ref_spec, &ref_flags, cand_buf, tau)
}

/// Same scoring logic as [`score_logmel_detailed`], reusing a precomputed
/// [`LogMelContext`] and reference spectrogram so callers that also derive
/// τ (`audio_threshold`) do not build the FFT plan or compute the reference
/// spectrogram twice.
pub fn score_logmel_detailed_with_ref(
    ctx: &LogMelContext,
    ref_spec: &[LogMelFrame],
    ref_flags: &[FrameFlags],
    cand_buf: &[i16],
    tau: f64,
) -> Option<AudioScore> {
    if ref_spec.is_empty() || ref_flags.iter().all(|f| f.silent) {
        return None;
    }
    let (cand_spec, cand_flags) = log_mel_spectrogram(ctx, cand_buf);
    // If the candidate produced fewer analysis frames (ran short), or
    // any frame is truly null (~zero i16 RMS), the log-mel vector is
    // pure floor — no spectral shape to compare. Those frames take a
    // hard 0 via the null check below; floor_frame is still used so
    // missing cand frames line up positionally, but its l1_diff result
    // is never consulted for null cases.
    let floor_frame: LogMelFrame = [LOGMEL_EPS.ln(); LOGMEL_N_MEL];

    let n = ref_spec.len();
    let mut per_frame: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut sum = 0.0;
    let mut count = 0u32;
    for i in 0..n {
        let rf = ref_flags[i];
        let cf = cand_flags.get(i).copied().unwrap_or(FrameFlags { silent: true, null: true });
        if rf.silent && cf.silent {
            per_frame.push(None);
            continue;
        }
        // Hard-0 when exactly one side produced no signal at all. CMN
        // is a shape comparison and there is no shape in a null frame;
        // short-circuit so silence-vs-loud reads as the miss it is.
        // "quiet but non-null" (cand at −60 dB with real content) takes
        // the CMN path — that's the whole point of CMN.
        if rf.null != cf.null {
            per_frame.push(Some(0.0));
            count += 1;
            continue;
        }
        let cand_frame = cand_spec.get(i).unwrap_or(&floor_frame);
        let d = l1_diff(&ref_spec[i], cand_frame);
        let s = frame_score_audio(d, tau);
        per_frame.push(Some(s));
        sum += s;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some(AudioScore { mean: sum / count as f64, per_frame })
    }
}

/// Convenience: build context + spectrogram + τ in one call, for
/// callers (e.g. refcache precompute) that only have the reference.
pub fn derive_threshold(ref_buf: &[i16], audio_rate: u32) -> f64 {
    let ctx = LogMelContext::new(audio_rate);
    let (spec, flags) = log_mel_spectrogram(&ctx, ref_buf);
    audio_threshold(&spec, &flags)
}

/// Envelope correlation between two interleaved i16 stereo buffers.
/// Diagnostic only; not the scored metric.
///
/// Returns `None` if both sides are all-silent or too short for a
/// meaningful comparison (< 20 envelope windows).
pub fn envelope_correlation(ref_buf: &[i16], cand_buf: &[i16], rate: u32) -> Option<f64> {
    let win = (rate as usize * 20 / 1000).max(2); // 20ms in samples

    let ref_l: Vec<f64> = ref_buf.chunks(2).map(|c| c[0] as f64).collect();
    let cand_l: Vec<f64> = cand_buf.chunks(2).map(|c| c[0] as f64).collect();

    let ref_nz = ref_l.iter().position(|&s| s != 0.0)?;
    let cand_nz = cand_l.iter().position(|&s| s != 0.0)?;

    let ref_l = &ref_l[ref_nz..];
    let cand_l = &cand_l[cand_nz..];

    let n = ref_l.len().min(cand_l.len());
    let nw = n / win;
    if nw < 20 {
        return None;
    }

    let ref_env: Vec<f64> = (0..nw)
        .map(|i| {
            let slice = &ref_l[i * win..(i + 1) * win];
            (slice.iter().map(|s| s * s).sum::<f64>() / win as f64).sqrt()
        })
        .collect();
    let cand_env: Vec<f64> = (0..nw)
        .map(|i| {
            let slice = &cand_l[i * win..(i + 1) * win];
            (slice.iter().map(|s| s * s).sum::<f64>() / win as f64).sqrt()
        })
        .collect();

    let search = 20.min(nw / 4);
    let ne = nw.saturating_sub(search * 2);
    if ne < 10 {
        return None;
    }

    let mut best = -1.0f64;
    for shift in -(search as i32)..=(search as i32) {
        let (a, b) = if shift >= 0 {
            let s = shift as usize;
            (&ref_env[s..s + ne], &cand_env[..ne])
        } else {
            let s = (-shift) as usize;
            (&ref_env[..ne], &cand_env[s..s + ne])
        };
        best = best.max(pearson(a, b));
    }
    Some(best.max(0.0))
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma: f64 = a.iter().sum::<f64>() / n;
    let mb: f64 = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (ai, bi) in a.iter().zip(b) {
        let da = ai - ma;
        let db = bi - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va < 1e-18 || vb < 1e-18 {
        return 0.0;
    }
    cov / (va.sqrt() * vb.sqrt())
}

/// Public alias for the internal `quantile` so external callers can
/// reuse the same routine with their own `q`.
pub fn quantile_pub(values: &[f64], q: f64) -> f64 {
    quantile(values, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_mel_filterbank(audio_rate: u32) -> Vec<Vec<f64>> {
        let n_bins = LOGMEL_FFT_SIZE / 2 + 1;
        let fmax = (audio_rate as f64 / 2.0).min(LOGMEL_F_MAX_CAP);
        let mel_min = hz_to_mel(LOGMEL_F_MIN);
        let mel_max = hz_to_mel(fmax);
        let mut boundaries = Vec::with_capacity(LOGMEL_N_MEL + 2);
        for i in 0..(LOGMEL_N_MEL + 2) {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / (LOGMEL_N_MEL as f64 + 1.0);
            boundaries.push(mel_to_hz(m) * LOGMEL_FFT_SIZE as f64 / audio_rate as f64);
        }
        let mut filters = Vec::with_capacity(LOGMEL_N_MEL);
        for f in 0..LOGMEL_N_MEL {
            let (lo, mid, hi) = (boundaries[f], boundaries[f + 1], boundaries[f + 2]);
            let mut row = vec![0.0; n_bins];
            for (k, slot) in row.iter_mut().enumerate() {
                let kf = k as f64;
                *slot = if kf <= lo || kf >= hi {
                    0.0
                } else if kf <= mid {
                    (kf - lo) / (mid - lo).max(1e-9)
                } else {
                    (hi - kf) / (hi - mid).max(1e-9)
                };
            }
            filters.push(row);
        }
        filters
    }

    #[test]
    fn sparse_mel_filterbank_matches_dense_bit_exact() {
        let n_bins = LOGMEL_FFT_SIZE / 2 + 1;
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(LOGMEL_FFT_SIZE);
        let win = hann_window();

        // Synthetic stereo buffer including extreme i16 values and odd trailing sample.
        let stereo: Vec<i16> = (0..4097)
            .map(|i| {
                if i % 6 == 0 {
                    i16::MIN
                } else if i % 6 == 2 {
                    i16::MAX
                } else {
                    ((i * 97) % 24000 - 12000) as i16
                }
            })
            .collect();

        for rate in [160u32, 22050, 32768, 65536] {
            let ctx = LogMelContext::new(rate);
            let dense = dense_mel_filterbank(rate);
            let (spec, flags) = log_mel_spectrogram(&ctx, &stereo);
            let left: Vec<f64> = stereo.chunks(2).map(|c| c[0] as f64).collect();
            let expected_frames = 1 + (left.len() - LOGMEL_FFT_SIZE) / ctx.hop();
            assert_eq!(spec.len(), expected_frames);
            assert_eq!(flags.len(), expected_frames);

            let mut buf = vec![Complex { re: 0.0, im: 0.0 }; LOGMEL_FFT_SIZE];
            for (fi, frame) in spec.iter().enumerate() {
                let start = fi * ctx.hop();
                let slice = &left[start..start + LOGMEL_FFT_SIZE];
                let rms = (slice.iter().map(|x| x * x).sum::<f64>() / LOGMEL_FFT_SIZE as f64).sqrt();
                assert_eq!(flags[fi].silent, rms < LOGMEL_SILENCE_RMS);
                assert_eq!(flags[fi].null, rms < LOGMEL_NULL_RMS);
                for i in 0..LOGMEL_FFT_SIZE {
                    buf[i] = Complex { re: slice[i] * win[i], im: 0.0 };
                }
                fft.process(&mut buf);
                for (m, row) in dense.iter().enumerate() {
                    let mut e = 0.0;
                    for (k, &w) in row.iter().enumerate().take(n_bins) {
                        e += w * buf[k].norm_sqr();
                    }
                    let expected = (e + LOGMEL_EPS).ln();
                    assert_eq!(
                        frame[m].to_bits(),
                        expected.to_bits(),
                        "rate={rate} frame={fi} mel={m}: got={} expected={expected}",
                        frame[m]
                    );
                }
            }
        }
    }

    #[test]
    fn audio_edge_cases_and_shared_ref_parity() {
        let ctx = LogMelContext::new(32768);
        assert!(log_mel_spectrogram(&ctx, &[]).0.is_empty());
        assert!(log_mel_spectrogram(&ctx, &[100, -100, 200, -200]).0.is_empty());
        // Odd length with exactly LOGMEL_FFT_SIZE left samples (2*1024 - 1 = 2047):
        // matches `chunks(2)` semantics and produces exactly 1 STFT frame.
        let odd_exact = vec![1000i16; 2 * LOGMEL_FFT_SIZE - 1];
        assert_eq!(log_mel_spectrogram(&ctx, &odd_exact).0.len(), 1);

        let silent = vec![0i16; 8192];
        assert_eq!(derive_threshold(&silent, 32768), 0.0);
        assert!(score_logmel(&silent, &silent, 32768, 0.0).is_none());

        // Loud reference vs quiet-but-non-null candidate vs null candidate.
        let loud: Vec<i16> = (0..16384)
            .map(|i| if (i / 2) % 32 < 16 { 12000 } else { -12000 })
            .collect();
        let quiet: Vec<i16> = (0..16384)
            .map(|i| if (i / 2) % 32 < 16 { 12 } else { -12 })
            .collect();
        let tau = derive_threshold(&loud, 32768);
        let s_direct = score_logmel_detailed(&loud, &quiet, 32768, tau).unwrap();
        let (ref_spec, ref_flags) = log_mel_spectrogram(&ctx, &loud);
        let s_shared = score_logmel_detailed_with_ref(&ctx, &ref_spec, &ref_flags, &quiet, tau).unwrap();
        assert_eq!(s_direct.mean.to_bits(), s_shared.mean.to_bits());
        assert_eq!(s_direct.per_frame.len(), s_shared.per_frame.len());
        for (a, b) in s_direct.per_frame.iter().zip(s_shared.per_frame.iter()) {
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
        // Quiet-but-non-null with identical waveform shape scores high via CMN.
        assert!(s_direct.mean > 0.99);
        // Null candidate vs loud reference takes the hard-0 path.
        let s_null = score_logmel_detailed_with_ref(&ctx, &ref_spec, &ref_flags, &silent, tau).unwrap();
        assert_eq!(s_null.mean, 0.0);

        // Multi-threaded log_mel_spectrogram_parallel matches single-threaded bit-exact.
        let (par_spec, par_flags) = log_mel_spectrogram_parallel(&ctx, &loud, 4);
        assert_eq!(ref_spec.len(), par_spec.len());
        for (a, b) in ref_spec.iter().zip(par_spec.iter()) {
            for m in 0..LOGMEL_N_MEL {
                assert_eq!(a[m].to_bits(), b[m].to_bits());
            }
        }
        for (a, b) in ref_flags.iter().zip(par_flags.iter()) {
            assert_eq!(a.silent, b.silent);
            assert_eq!(a.null, b.null);
        }

        // Cross-backend SIMD RMS parity including extreme i16::MIN and odd lengths.
        let extreme_odd: Vec<i16> = (0..4097)
            .map(|i| if i % 4 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let sc_rms = rms_stereo_left_scalar(&extreme_odd);
        assert_eq!(rms_stereo_left(&extreme_odd).to_bits(), sc_rms.to_bits());
        #[cfg(target_arch = "x86_64")]
        {
            if crate::audio_simd::has_avx2() {
                assert_eq!(
                    unsafe { crate::audio_simd::rms_stereo_left_avx2(&extreme_odd) }.to_bits(),
                    sc_rms.to_bits()
                );
            }
            if crate::audio_simd::has_avx512() {
                assert_eq!(
                    unsafe { crate::audio_simd::rms_stereo_left_avx512(&extreme_odd) }.to_bits(),
                    sc_rms.to_bits()
                );
            }
        }
    }
}
