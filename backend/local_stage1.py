"""Zero-API-cost local Stage 1 play detector using parallel ffmpeg feature extraction,
continuous game-timeline stitching, .npz curve caching, and game-adaptive SET->SNAP
+ hybrid whistle-first detection.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from backend.config import DEFAULT_LOCAL_STAGE1_HWACCEL, DEFAULT_LOCAL_STAGE1_WORKERS, VALID_LOCAL_STAGE1_HWACCELS
from backend.video import ProxySegment

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

# --- Feature extraction constants ---
VIDEO_CROP_FILTER = "crop=iw:ih*0.65:0:ih*0.20,fps=3,scale=320:180"
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
FRAME_BYTES = FRAME_WIDTH * FRAME_HEIGHT
VIDEO_FPS = 3

AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SEC = 0.25
AUDIO_WINDOW_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_WINDOW_SEC)  # 4000 samples
WHISTLE_BAND_LOW_HZ = 2600.0
WHISTLE_BAND_HIGH_HZ = 4000.0
REF_BAND_LOW_HZ = 400.0
REF_BAND_HIGH_HZ = 2200.0

CACHE_FILENAME = "local_stage1_curves.npz"
CACHE_SCHEMA_VERSION = 1

# --- Tunable adaptive SET->SNAP & whistle constants ---
BASELINE_WINDOW_SEC = 240  # Centered rolling window (falls back to available edges)
MAD_FLOOR = 0.25
SET_THRESH_MAD_MULT = 0.35      # set_thresh = local_med + 0.35 * local_mad (quiet pre-snap)
BURST_FLOOR_MAD_MULT = 0.85     # burst_floor = local_med + 0.85 * local_mad
CALM_THRESH_MAD_MULT = 0.25     # calm_thresh = local_med + 0.25 * local_mad
SNAP_RATIO_MULT = 1.45          # c >= max(burst_floor, b * 1.45)

# Tuned for max(2600-4000 Hz) / (median(400-2200 Hz) + 1e-6) tonal peak ratio
# (rather than mean/mean ratio, so short crisp whistles stand out while broadband wind stays low).
WHISTLE_STRONG_MULT = 3.5
WHISTLE_NORMAL_MULT = 2.6
WHISTLE_STRONG_FLOOR = 6.0
WHISTLE_NORMAL_FLOOR = 4.5
WHISTLE_MIN_SEP_SEC = 10.0

# --- Windowing & merging constants ---
CANDIDATE_COOLDOWN_SEC = 10.0
PRE_SNAP_PAD_SEC = 2.0
POST_WHISTLE_PAD_SEC = 3.0
POST_CALM_PAD_SEC = 2.0
CALM_CONSECUTIVE_SEC = 2
WHISTLE_SEARCH_MIN_SEC = 2.0
WHISTLE_SEARCH_MAX_SEC = 35.0
MAX_PLAY_DURATION_SEC = 35.0
MERGE_OVERLAP_TOL_SEC = 2.0
LONG_CLIP_REVIEW_SEC = 22.0


def _normalize_hwaccel(hwaccel: str | None) -> str:
    val = str(hwaccel or DEFAULT_LOCAL_STAGE1_HWACCEL).strip().lower()
    return val if val in VALID_LOCAL_STAGE1_HWACCELS else DEFAULT_LOCAL_STAGE1_HWACCEL


def _effective_workers(requested: int | None, num_segments: int) -> int:
    cpu_cap = max(1, os.cpu_count() or 1)
    req = int(requested) if requested is not None else DEFAULT_LOCAL_STAGE1_WORKERS
    return max(1, min(req, cpu_cap, max(1, num_segments)))


def extract_segment_motion_curve(
    segment_path: Path,
    *,
    hwaccel: str = DEFAULT_LOCAL_STAGE1_HWACCEL,
) -> np.ndarray:
    """Extract 1-second mean absolute grayscale pixel diff curve from a video segment.

    Places `-skip_frame noref` (and optional `-hwaccel <mode>`) before `-i`, crops out
    sky/stands and near sideline via `crop=iw:ih*0.65:0:ih*0.20`, downscales to
    320x180 @ 3 fps grayscale rawvideo, and buckets consecutive frame diffs into 1s bins.
    """
    seg = Path(segment_path)
    mode = _normalize_hwaccel(hwaccel)

    def _run_ffmpeg(use_hwaccel: str) -> subprocess.CompletedProcess[bytes]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-skip_frame", "noref"]
        if use_hwaccel != "none":
            cmd.extend(["-hwaccel", use_hwaccel])
        cmd.extend(
            [
                "-i",
                str(seg),
                "-an",
                "-vf",
                VIDEO_CROP_FILTER,
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        return subprocess.run(cmd, capture_output=True)

    res = _run_ffmpeg(mode)
    if res.returncode != 0 and mode != "none":
        logger.warning(
            "Local Stage 1 hwaccel=%s failed on %s (%s) — retrying without hwaccel",
            mode,
            seg.name,
            res.stderr.decode("utf-8", errors="ignore")[-200:].strip(),
        )
        res = _run_ffmpeg("none")

    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore")[-400:]
        raise RuntimeError(f"Local Stage 1 motion extraction failed on {seg.name}: {err}")

    raw = res.stdout
    n_frames = len(raw) // FRAME_BYTES
    if n_frames < 2:
        return np.zeros(0, dtype=np.float32)

    frames = np.frombuffer(raw[: n_frames * FRAME_BYTES], dtype=np.uint8).reshape((n_frames, FRAME_HEIGHT, FRAME_WIDTH))
    diffs = np.mean(
        np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)),
        axis=(1, 2),
    )

    # Bucket consecutive diffs into 1-second averages (VIDEO_FPS frames per second)
    n_secs = max(1, int(math.ceil(n_frames / float(VIDEO_FPS))))
    out = np.zeros(n_secs, dtype=np.float32)
    for sec in range(n_secs):
        lo = sec * VIDEO_FPS
        hi = min(len(diffs), lo + VIDEO_FPS)
        if hi > lo:
            out[sec] = float(np.mean(diffs[lo:hi]))
        elif len(diffs) > 0:
            out[sec] = float(diffs[-1])
    return out


def extract_segment_whistle_curve(segment_path: Path) -> np.ndarray:
    """Extract 0.25-second FFT tonal peak ratio curve from a segment's audio track.

    Ratio per 4000-sample (0.25s @ 16 kHz mono) window:
        max(2600-4000 Hz) / (median(400-2200 Hz) + 1e-6)
    """
    seg = Path(segment_path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(seg),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore")[-250:].strip()
        # Silent/no-audio streams return empty whistle ratios instead of crashing Stage 1
        logger.warning("Local Stage 1 audio extraction skipped on %s: %s", seg.name, err)
        return np.zeros(0, dtype=np.float32)

    raw = res.stdout
    n_samples = len(raw) // 2
    n_windows = n_samples // AUDIO_WINDOW_SAMPLES
    if n_windows <= 0:
        return np.zeros(0, dtype=np.float32)

    pcm = (
        np.frombuffer(raw[: n_windows * AUDIO_WINDOW_SAMPLES * 2], dtype=np.int16)
        .astype(np.float32)
        .reshape((n_windows, AUDIO_WINDOW_SAMPLES))
    )
    hann = np.hanning(AUDIO_WINDOW_SAMPLES).astype(np.float32)
    spec = np.abs(np.fft.rfft(pcm * hann, axis=1))
    freqs = np.fft.rfftfreq(AUDIO_WINDOW_SAMPLES, d=1.0 / float(AUDIO_SAMPLE_RATE))

    whistle_mask = (freqs >= WHISTLE_BAND_LOW_HZ) & (freqs <= WHISTLE_BAND_HIGH_HZ)
    ref_mask = (freqs >= REF_BAND_LOW_HZ) & (freqs <= REF_BAND_HIGH_HZ)

    whistle_peak = np.max(spec[:, whistle_mask], axis=1)
    ref_median = np.median(spec[:, ref_mask], axis=1)
    ratios = whistle_peak / (ref_median + 1e-6)
    return ratios.astype(np.float32)


def stitch_segment_curves(
    segment_curves: Sequence[tuple[ProxySegment, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Stitch per-segment motion (1s) and whistle (0.25s) curves into one continuous game timeline.

    For overlapping segment windows:
      - Motion uses the interior-most segment observation to minimize GOP/seek edge artifacts.
      - Whistle uses the elementwise max so crisp peaks are never averaged down.
    """
    if not segment_curves:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0

    total_duration = max(float(seg.end_offset_sec) for seg, _, _ in segment_curves)
    motion_len = max(1, int(math.ceil(total_duration)))
    whistle_len = max(1, int(math.ceil(total_duration / AUDIO_WINDOW_SEC)))

    motion_out = np.zeros(motion_len, dtype=np.float32)
    motion_best_edge_dist = np.full(motion_len, -1.0, dtype=np.float32)
    whistle_out = np.zeros(whistle_len, dtype=np.float32)

    for seg, seg_motion, seg_whistle in segment_curves:
        seg_start = max(0.0, float(seg.start_offset_sec))
        seg_end = max(seg_start, float(seg.end_offset_sec))
        seg_dur = max(1e-3, seg_end - seg_start)

        m_start_idx = int(round(seg_start))
        for local_i, val in enumerate(seg_motion):
            g_i = m_start_idx + local_i
            if g_i < 0 or g_i >= motion_len:
                continue
            local_t = float(local_i) + 0.5
            edge_dist = min(local_t, max(0.0, seg_dur - local_t))
            if edge_dist >= motion_best_edge_dist[g_i]:
                motion_best_edge_dist[g_i] = edge_dist
                motion_out[g_i] = float(val)

        w_start_idx = int(round(seg_start / AUDIO_WINDOW_SEC))
        if len(seg_whistle) > 0:
            hi = min(whistle_len, w_start_idx + len(seg_whistle))
            src_hi = hi - w_start_idx
            if hi > w_start_idx and src_hi > 0:
                whistle_out[w_start_idx:hi] = np.maximum(
                    whistle_out[w_start_idx:hi],
                    seg_whistle[:src_hi].astype(np.float32),
                )

    return motion_out, whistle_out, total_duration


def _build_cache_signature(segments: Sequence[ProxySegment], hwaccel: str) -> str:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "video_fps": VIDEO_FPS,
        "audio_window_sec": AUDIO_WINDOW_SEC,
        "hwaccel": _normalize_hwaccel(hwaccel),
        "segments": [
            {
                "index": int(seg.index),
                "name": Path(seg.path).name,
                "start_offset_sec": round(float(seg.start_offset_sec), 3),
                "end_offset_sec": round(float(seg.end_offset_sec), 3),
                "size_bytes": int(seg.size_bytes or (Path(seg.path).stat().st_size if Path(seg.path).is_file() else 0)),
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, sort_keys=True)


def load_curves_cache(cache_path: Path, expected_sig: str) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Load stitched curves from .npz cache if present and matching the segment signature."""
    path = Path(cache_path)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            sig = str(data["signature"].item())
            if sig != expected_sig:
                return None
            motion = np.asarray(data["motion"], dtype=np.float32)
            whistle = np.asarray(data["whistle"], dtype=np.float32)
            total_dur = float(data["total_duration"].item())
            return motion, whistle, total_dur
    except Exception as exc:
        logger.warning("Local Stage 1 curve cache %s unreadable (%s) — recomputing", path.name, exc)
        return None


def save_curves_cache(
    cache_path: Path,
    signature: str,
    motion: np.ndarray,
    whistle: np.ndarray,
    total_duration: float,
) -> None:
    """Atomically persist stitched motion/whistle curves to .npz inside proxy_dir."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        signature=np.array(signature),
        motion=np.asarray(motion, dtype=np.float32),
        whistle=np.asarray(whistle, dtype=np.float32),
        total_duration=np.array(float(total_duration), dtype=np.float64),
    )
    os.replace(tmp_path, path)


def _rolling_median_and_mad(
    values: np.ndarray,
    window: int = BASELINE_WINDOW_SEC,
    mad_floor: float = MAD_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered rolling median and MAD (falling back to available window near edges)."""
    n = len(values)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty

    arr = np.asarray(values, dtype=np.float32)
    half = max(1, int(window) // 2)
    med = np.empty(n, dtype=np.float32)
    mad = np.empty(n, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        sl = arr[lo:hi]
        m = float(np.median(sl))
        med[i] = m
        mad[i] = max(float(mad_floor), float(np.median(np.abs(sl - m))))
    return med, mad


def _evaluate_set_snap(
    motion: np.ndarray,
    set_thresh: np.ndarray,
    burst_floor: np.ndarray,
    local_mad: np.ndarray,
    sec: int,
) -> tuple[bool, float]:
    """Check adaptive SET -> SNAP at integer second `sec`.

    Requires a 3-second pre-snap median `b <= set_thresh[sec]` followed by
    `c >= max(burst_floor[sec], b * SNAP_RATIO_MULT)`.
    Returns `(is_valid, strength_score)`.
    """
    if sec < 3 or sec >= len(motion):
        return False, 0.0
    b = float(np.median(motion[sec - 3 : sec]))
    c = float(motion[sec])
    if b > float(set_thresh[sec]):
        return False, 0.0
    min_burst = max(float(burst_floor[sec]), b * SNAP_RATIO_MULT)
    if c < min_burst:
        return False, 0.0
    strength = (c - b) / max(float(local_mad[sec]), MAD_FLOOR)
    return True, strength


def _compute_whistle_per_sec_and_thresholds(
    whistle_ratios: np.ndarray,
    window_sec: int = BASELINE_WINDOW_SEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-second max whistle ratios and adaptive strong/normal thresholds at 0.25s resolution."""
    n_w = len(whistle_ratios)
    if n_w == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    win_per_sec = max(1, int(round(1.0 / AUDIO_WINDOW_SEC)))
    n_sec = max(1, int(math.ceil(n_w / float(win_per_sec))))
    whistle_1s = np.zeros(n_sec, dtype=np.float32)
    for s in range(n_sec):
        lo = s * win_per_sec
        hi = min(n_w, lo + win_per_sec)
        whistle_1s[s] = float(np.max(whistle_ratios[lo:hi]))

    # Adaptive rolling median on the whistle ratio timeline (per-second baseline for speed & stability)
    half = max(1, int(window_sec) // 2)
    roll_med_1s = np.empty(n_sec, dtype=np.float32)
    for s in range(n_sec):
        lo = max(0, s - half)
        hi = min(n_sec, s + half + 1)
        roll_med_1s[s] = float(np.median(whistle_1s[lo:hi]))

    strong_1s = np.maximum(WHISTLE_STRONG_FLOOR, roll_med_1s * WHISTLE_STRONG_MULT)
    normal_1s = np.maximum(WHISTLE_NORMAL_FLOOR, roll_med_1s * WHISTLE_NORMAL_MULT)

    idx_sec = np.minimum(n_sec - 1, np.arange(n_w) // win_per_sec)
    strong_thresh = strong_1s[idx_sec].astype(np.float32)
    normal_thresh = normal_1s[idx_sec].astype(np.float32)
    return whistle_1s, strong_thresh, normal_thresh


def _find_whistle_peaks(
    whistle_ratios: np.ndarray,
    thresholds: np.ndarray,
    *,
    min_sep_sec: float = WHISTLE_MIN_SEP_SEC,
) -> list[tuple[float, float]]:
    """Find whistle peaks separated by at least `min_sep_sec`, keeping the strongest peak per burst."""
    if len(whistle_ratios) == 0 or len(thresholds) == 0:
        return []
    hits = np.flatnonzero(whistle_ratios >= thresholds)
    if len(hits) == 0:
        return []

    peaks: list[tuple[float, float]] = []
    cur_best_t = float(hits[0]) * AUDIO_WINDOW_SEC
    cur_best_val = float(whistle_ratios[hits[0]])
    for idx in hits[1:]:
        t = float(idx) * AUDIO_WINDOW_SEC
        val = float(whistle_ratios[idx])
        if (t - cur_best_t) < min_sep_sec:
            if val > cur_best_val:
                cur_best_t = t
                cur_best_val = val
        else:
            peaks.append((cur_best_t, cur_best_val))
            cur_best_t = t
            cur_best_val = val
    peaks.append((cur_best_t, cur_best_val))
    return peaks


def _is_in_cooldown(
    sec: float,
    candidates: Sequence[dict[str, Any]],
    cooldown_sec: float = CANDIDATE_COOLDOWN_SEC,
) -> bool:
    for c in candidates:
        if (float(c["start_sec"]) - cooldown_sec) <= sec <= (float(c["end_sec"]) + cooldown_sec):
            return True
    return False


def detect_plays_from_curves(
    motion_1s: np.ndarray,
    whistle_ratios: np.ndarray,
    total_duration_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Run two-pass game-adaptive SET->SNAP + hybrid whistle detection on stitched curves.

    Pass 1 (Whistle-first anchors):
      Strong whistles separated by >= 10s search backward [w_s - 35s, w_s - 2s] for the
      strongest SET->SNAP transition -> (max(0, snap_s - 2.0), w_s + 3.0, whistle_detected=True).

    Pass 2 (Forward motion sweep):
      Fills uncovered timeline gaps (10s cooldown around existing candidates). On SET->SNAP:
        - Normal whistle in [snap_s + 2s, snap_s + 35s] -> close at w_s + 3.0 (whistle_detected=True).
        - Otherwise motion-calm walk until 2 consecutive seconds <= local_med + 0.25*local_mad,
          adding +2.0s post-roll with a 35s safety cap.
    """
    motion = np.asarray(motion_1s, dtype=np.float32)
    whistle = np.asarray(whistle_ratios, dtype=np.float32)
    if len(motion) < 4:
        return []

    dur = float(total_duration_sec) if (total_duration_sec is not None and total_duration_sec > 0) else float(len(motion))
    local_med, local_mad = _rolling_median_and_mad(motion, window=BASELINE_WINDOW_SEC, mad_floor=MAD_FLOOR)
    set_thresh = local_med + SET_THRESH_MAD_MULT * local_mad
    burst_floor = local_med + BURST_FLOOR_MAD_MULT * local_mad
    calm_thresh = local_med + CALM_THRESH_MAD_MULT * local_mad

    _whistle_1s, strong_w_thresh, normal_w_thresh = _compute_whistle_per_sec_and_thresholds(
        whistle, window_sec=BASELINE_WINDOW_SEC
    )
    strong_whistles = _find_whistle_peaks(whistle, strong_w_thresh, min_sep_sec=WHISTLE_MIN_SEP_SEC)

    candidates: list[dict[str, Any]] = []

    # --- Pass 1: Whistle-first anchors ---
    for w_s, _w_val in strong_whistles:
        search_hi = min(len(motion) - 1, int(math.floor(w_s - WHISTLE_SEARCH_MIN_SEC)))
        search_lo = max(3, int(math.floor(w_s - WHISTLE_SEARCH_MAX_SEC)))
        if search_hi < search_lo:
            continue

        best_snap: int | None = None
        best_strength = -1.0
        for s in range(search_lo, search_hi + 1):
            ok, strength = _evaluate_set_snap(motion, set_thresh, burst_floor, local_mad, s)
            if ok and strength > best_strength:
                best_strength = strength
                best_snap = s

        if best_snap is None:
            continue

        start_sec = max(0.0, float(best_snap) - PRE_SNAP_PAD_SEC)
        end_sec = min(dur, float(w_s) + POST_WHISTLE_PAD_SEC)
        if end_sec <= start_sec + 1.0:
            continue

        candidates.append(
            {
                "start_sec": round(start_sec, 2),
                "end_sec": round(end_sec, 2),
                "whistle_detected": True,
                "whistle_sec": round(float(w_s), 2),
                "snap_sec": float(best_snap),
                "ai_confidence": 0.85,
            }
        )

    # --- Pass 2: Forward motion sweep (fills un-whistled gaps) ---
    pass1_snapshot = list(candidates)
    s = 3
    while s < len(motion):
        if _is_in_cooldown(float(s), pass1_snapshot, CANDIDATE_COOLDOWN_SEC) or _is_in_cooldown(
            float(s), candidates, CANDIDATE_COOLDOWN_SEC
        ):
            s += 1
            continue

        ok, _strength = _evaluate_set_snap(motion, set_thresh, burst_floor, local_mad, s)
        if not ok:
            s += 1
            continue

        snap_s = s
        whistle_hit_sec: float | None = None
        if len(whistle) > 0:
            w_lo = max(0, int(math.ceil((snap_s + WHISTLE_SEARCH_MIN_SEC) / AUDIO_WINDOW_SEC)))
            w_hi = min(len(whistle), int(math.floor((snap_s + WHISTLE_SEARCH_MAX_SEC) / AUDIO_WINDOW_SEC)) + 1)
            if w_hi > w_lo:
                sub_hits = np.flatnonzero(whistle[w_lo:w_hi] >= normal_w_thresh[w_lo:w_hi])
                if len(sub_hits) > 0:
                    # Take the earliest whistle peak in [snap_s+2s, snap_s+35s] so we don't latch onto the next play
                    first_idx = w_lo + int(sub_hits[0])
                    whistle_hit_sec = float(first_idx) * AUDIO_WINDOW_SEC

        start_sec = max(0.0, float(snap_s) - PRE_SNAP_PAD_SEC)
        if whistle_hit_sec is not None:
            end_sec = min(dur, whistle_hit_sec + POST_WHISTLE_PAD_SEC)
            whistle_detected = True
            whistle_sec_val: float | None = round(whistle_hit_sec, 2)
            conf = 0.78
        else:
            # Motion-calm walk: stop once 2 consecutive seconds sit <= local_med + 0.25 * local_mad
            # with a generous 35-second safety cap so long kickoffs/returns/TDs are never clipped.
            cap_end = min(float(len(motion)), float(snap_s) + MAX_PLAY_DURATION_SEC)
            calm_end = cap_end
            consec_calm = 0
            walk_start = snap_s + 2
            walk_limit = min(len(motion), int(math.ceil(cap_end)))
            for t in range(walk_start, walk_limit):
                if float(motion[t]) <= float(calm_thresh[t]):
                    consec_calm += 1
                    if consec_calm >= CALM_CONSECUTIVE_SEC:
                        calm_end = float(t) + 1.0
                        break
                else:
                    consec_calm = 0
            end_sec = min(dur, min(calm_end + POST_CALM_PAD_SEC, float(snap_s) + MAX_PLAY_DURATION_SEC))
            whistle_detected = False
            whistle_sec_val = None
            conf = 0.62

        if end_sec > start_sec + 1.0:
            candidates.append(
                {
                    "start_sec": round(start_sec, 2),
                    "end_sec": round(end_sec, 2),
                    "whistle_detected": whistle_detected,
                    "whistle_sec": whistle_sec_val,
                    "snap_sec": float(snap_s),
                    "ai_confidence": conf,
                }
            )
            s = int(math.floor(end_sec + CANDIDATE_COOLDOWN_SEC)) + 1
        else:
            s += 1

    # --- Sort chronologically & merge any overlapping windows within 2 seconds ---
    candidates.sort(key=lambda c: (float(c["start_sec"]), float(c["end_sec"])))
    merged: list[dict[str, Any]] = []
    for cand in candidates:
        if merged and float(cand["start_sec"]) <= float(merged[-1]["end_sec"]) + MERGE_OVERLAP_TOL_SEC:
            prev = merged[-1]
            prev["end_sec"] = round(max(float(prev["end_sec"]), float(cand["end_sec"])), 2)
            if cand.get("whistle_detected") and not prev.get("whistle_detected"):
                prev["whistle_detected"] = True
                prev["whistle_sec"] = cand.get("whistle_sec")
            prev["ai_confidence"] = round(max(float(prev["ai_confidence"]), float(cand["ai_confidence"])), 2)
        else:
            merged.append(dict(cand))

    # Return Stage 2-compatible play dicts with local detector metadata
    results: list[dict[str, Any]] = []
    for c in merged:
        s_sec = round(max(0.0, float(c["start_sec"])), 2)
        e_sec = round(max(s_sec + 0.5, float(c["end_sec"])), 2)
        w_det = bool(c.get("whistle_detected"))
        w_sec = c.get("whistle_sec")
        clip_dur = e_sec - s_sec
        note_tag = "whistle" if w_det else "motion"
        notes = f"[LOCAL Stage 1: {note_tag}]"
        needs_rev = 0
        if clip_dur > LONG_CLIP_REVIEW_SEC:
            needs_rev = 1
            notes = f"{notes} Long clip (>{int(LONG_CLIP_REVIEW_SEC)}s) - verify boundaries"
        results.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "quarter": "1",
                "phase": "",
                "down": None,
                "distance": None,
                "ai_down": None,
                "ai_distance": None,
                "ai_dd_confidence": "none",
                "hash": "",
                "field_zone": "",
                "play_type": "",
                "formation": "",
                "formation_source": "generic",
                "concept": "",
                "concept_source": "generic",
                "direction": "",
                "result": "",
                "yards_gained": 0,
                "jersey_number": "",
                "notes": notes,
                "status": "ai_suggested",
                "stage2_status": "pending",
                "needs_review": needs_rev,
                "ai_confidence": round(float(c.get("ai_confidence") or 0.65), 2),
                "whistle_detected": w_det,
                "whistle_sec": round(float(w_sec), 2) if w_sec is not None else None,
                "detector": "local",
            }
        )
    return results


def run_local_stage1_detection(
    segments: Sequence[ProxySegment],
    cache_dir: Path,
    *,
    workers: int = DEFAULT_LOCAL_STAGE1_WORKERS,
    hwaccel: str = DEFAULT_LOCAL_STAGE1_HWACCEL,
    cancel_check: Callable[[], bool] | None = None,
    motion_extractor: Callable[..., np.ndarray] = extract_segment_motion_curve,
    whistle_extractor: Callable[[Path], np.ndarray] = extract_segment_whistle_curve,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run parallel extraction (with .npz caching), continuous stitching, and adaptive play detection.

    Returns `(play_candidates, stats_dict)`.
    """
    t0 = time.monotonic()
    hw = _normalize_hwaccel(hwaccel)
    cache_path = Path(cache_dir) / CACHE_FILENAME
    sig = _build_cache_signature(segments, hw)

    cached = load_curves_cache(cache_path, sig)
    cache_hit = cached is not None

    if cached is not None:
        motion_1s, whistle_ratios, total_duration = cached
        logger.info(
            "Local Stage 1: loaded cached curves from %s (motion=%ds, whistle=%d windows)",
            cache_path.name,
            len(motion_1s),
            len(whistle_ratios),
        )
    else:
        if cancel_check and cancel_check():
            raise RuntimeError("Local Stage 1 cancelled before feature extraction.")

        eff_workers = _effective_workers(workers, len(segments))
        logger.info(
            "Local Stage 1: extracting motion+whistle features on %d segment(s) with %d worker(s) (hwaccel=%s)",
            len(segments),
            eff_workers,
            hw,
        )

        def _extract_one(seg: ProxySegment) -> tuple[ProxySegment, np.ndarray, np.ndarray]:
            if cancel_check and cancel_check():
                raise RuntimeError("Local Stage 1 cancelled during feature extraction.")
            m_curve = motion_extractor(Path(seg.path), hwaccel=hw)
            w_curve = whistle_extractor(Path(seg.path))
            return seg, m_curve, w_curve

        ordered_results: list[tuple[ProxySegment, np.ndarray, np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futures = [pool.submit(_extract_one, seg) for seg in segments]
            for fut in futures:
                ordered_results.append(fut.result())

        motion_1s, whistle_ratios, total_duration = stitch_segment_curves(ordered_results)
        save_curves_cache(cache_path, sig, motion_1s, whistle_ratios, total_duration)

    candidates = detect_plays_from_curves(motion_1s, whistle_ratios, total_duration_sec=total_duration)
    whistle_count = sum(1 for c in candidates if c.get("whistle_detected"))
    motion_fallback_count = len(candidates) - whistle_count
    elapsed_sec = time.monotonic() - t0

    stats = {
        "detector": "local",
        "cache_hit": cache_hit,
        "cache_path": str(cache_path),
        "elapsed_sec": round(elapsed_sec, 3),
        "segment_count": len(segments),
        "total_duration_sec": round(total_duration, 2),
        "candidate_count": len(candidates),
        "whistle_trimmed_count": whistle_count,
        "motion_fallback_count": motion_fallback_count,
        "hwaccel": hw,
    }
    logger.info(
        "Local Stage 1 complete in %.2fs (cache_hit=%s, candidates=%d, whistle_trimmed=%d, motion_fallback=%d, hwaccel=%s)",
        elapsed_sec,
        cache_hit,
        len(candidates),
        whistle_count,
        motion_fallback_count,
        hw,
    )
    return candidates, stats
