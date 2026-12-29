"""Zero-API-cost local Stage 1 play detector matching test_local_snaps.py and
test_local_set_snap.py 1:1, with parallel segment extraction, continuous timeline
stitching, and .npz curve caching.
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

# --- Exact constants from test_local_snaps.py & test_local_set_snap.py ---
VIDEO_FPS = 5
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SEC = 1.0  # 1-second buckets (step = sr)

SET_THRESH = 3.2          # default signature parameter in test_local_set_snap.py
SET_BASE_MAX = 3.5        # literal check on line 54 of test_local_set_snap.py: `base <= 3.5`
MIN_SET_SEC = 1.0
BURST_RATIO = 1.45
MIN_BURST = 3.8
PRE_ROLL = 2.0
WHISTLE_THRESH = 2.0
WHISTLE_TAIL = 3.0
LONG_CLIP_REVIEW_SEC = 22.0

# Bumped cache filename + schema version to invalidate older 3fps/0.25s curves
CACHE_FILENAME = "local_stage1_curves_v2.npz"
CACHE_SCHEMA_VERSION = 2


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
    fps: int = VIDEO_FPS,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    hwaccel: str = DEFAULT_LOCAL_STAGE1_HWACCEL,
) -> np.ndarray:
    """Compute per-frame mean absolute grayscale pixel diff (1:1 with test_local_snaps.py).

    Command (when hwaccel == 'none'):
        ffmpeg -hide_banner -loglevel error -i <seg> -vf fps=5,scale=320:180 -f rawvideo -pix_fmt gray -
    Focuses on the middle 70% vertically in NumPy: [int(height*0.15):int(height*0.85), :].
    """
    seg = Path(segment_path)
    mode = _normalize_hwaccel(hwaccel)

    def _run_ffmpeg(use_hwaccel: str) -> tuple[np.ndarray, int, str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if use_hwaccel != "none":
            cmd.extend(["-hwaccel", use_hwaccel])
        cmd.extend(
            [
                "-i",
                str(seg),
                "-vf",
                f"fps={fps},scale={width}:{height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ]
        )
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_size = width * height
        y_lo = int(height * 0.15)
        y_hi = int(height * 0.85)
        prev = None
        diffs: list[float] = []
        stderr_bytes = b""
        try:
            assert proc.stdout is not None
            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
                if prev is not None:
                    f2d = frame.reshape((height, width))[y_lo:y_hi, :]
                    p2d = prev.reshape((height, width))[y_lo:y_hi, :]
                    diffs.append(float(np.mean(np.abs(f2d - p2d))))
                prev = frame
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                stderr_bytes = proc.stderr.read()
                proc.stderr.close()
            rc = proc.wait()
        return np.array(diffs, dtype=np.float32), rc, stderr_bytes.decode("utf-8", errors="ignore")

    diffs, rc, err = _run_ffmpeg(mode)
    if rc != 0 and mode != "none":
        logger.warning(
            "Local Stage 1 hwaccel=%s failed on %s (%s) — retrying without hwaccel",
            mode,
            seg.name,
            err[-200:].strip(),
        )
        diffs, rc, err = _run_ffmpeg("none")

    if rc != 0:
        raise RuntimeError(f"Local Stage 1 motion extraction failed on {seg.name}: {err[-400:]}")
    return diffs


def extract_segment_whistle_curve(
    segment_path: Path,
    *,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Compute 1-second mean/mean FFT whistle ratios (1:1 with test_local_set_snap.py).

    Command:
        ffmpeg -hide_banner -loglevel error -i <seg> -vn -ac 1 -ar 16000 -f s16le -
    Ratio per 1-second bucket:
        mean(spec[2600..4000 Hz]) / (mean(spec[400..2200 Hz]) + 1e-6)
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
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore")[-250:].strip()
        logger.warning("Local Stage 1 audio extraction skipped on %s: %s", seg.name, err)
        return np.zeros(0, dtype=np.float32)

    raw = res.stdout
    sig = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    step = sr  # 1-second buckets
    ratios: list[float] = []
    for i in range(len(sig) // step):
        chunk = sig[i * step : (i + 1) * step]
        spec = np.abs(np.fft.rfft(chunk))
        freqs = np.fft.rfftfreq(len(chunk), 1.0 / sr)
        w = np.mean(spec[(freqs >= 2600) & (freqs <= 4000)])
        base = np.mean(spec[(freqs >= 400) & (freqs <= 2200)]) + 1e-6
        ratios.append(float(w / base))
    return np.array(ratios, dtype=np.float32)


def stitch_segment_curves(
    segment_curves: Sequence[tuple[ProxySegment, np.ndarray, np.ndarray]],
    *,
    fps: int = VIDEO_FPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Stitch per-segment 5fps frame diffs and 1s whistle ratios onto one continuous game timeline.

    Uses the interior-most segment observation across overlap windows to avoid seek/edge artifacts.
    """
    if not segment_curves:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0

    total_duration = max(float(seg.end_offset_sec) for seg, _, _ in segment_curves)
    motion_len = max(1, int(math.ceil(total_duration * fps)))
    whistle_len = max(1, int(math.ceil(total_duration)))

    motion_out = np.zeros(motion_len, dtype=np.float32)
    motion_best_edge_dist = np.full(motion_len, -1.0, dtype=np.float32)
    whistle_out = np.zeros(whistle_len, dtype=np.float32)
    whistle_best_edge_dist = np.full(whistle_len, -1.0, dtype=np.float32)
    has_any_audio = False

    for seg, seg_diffs, seg_ratios in segment_curves:
        seg_start = max(0.0, float(seg.start_offset_sec))
        seg_end = max(seg_start, float(seg.end_offset_sec))
        seg_dur = max(1e-3, seg_end - seg_start)

        m_start_idx = int(round(seg_start * fps))
        for local_i, val in enumerate(seg_diffs):
            g_i = m_start_idx + local_i
            if g_i < 0 or g_i >= motion_len:
                continue
            local_t = (float(local_i) + 0.5) / float(fps)
            edge_dist = min(local_t, max(0.0, seg_dur - local_t))
            if edge_dist >= motion_best_edge_dist[g_i]:
                motion_best_edge_dist[g_i] = edge_dist
                motion_out[g_i] = float(val)

        if len(seg_ratios) > 0:
            has_any_audio = True
            w_start_idx = int(round(seg_start))
            for local_s, val in enumerate(seg_ratios):
                g_s = w_start_idx + local_s
                if g_s < 0 or g_s >= whistle_len:
                    continue
                local_t = float(local_s) + 0.5
                edge_dist = min(local_t, max(0.0, seg_dur - local_t))
                if edge_dist >= whistle_best_edge_dist[g_s]:
                    whistle_best_edge_dist[g_s] = edge_dist
                    whistle_out[g_s] = float(val)

    if not has_any_audio:
        whistle_out = np.zeros(0, dtype=np.float32)
    return motion_out, whistle_out, total_duration


def _build_cache_signature(segments: Sequence[ProxySegment], hwaccel: str) -> str:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "video_fps": VIDEO_FPS,
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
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
            diffs = np.asarray(data["motion"], dtype=np.float32)
            ratios = np.asarray(data["whistle"], dtype=np.float32)
            total_dur = float(data["total_duration"].item())
            return diffs, ratios, total_dur
    except Exception as exc:
        logger.warning("Local Stage 1 curve cache %s unreadable (%s) — recomputing", path.name, exc)
        return None


def save_curves_cache(
    cache_path: Path,
    signature: str,
    diffs: np.ndarray,
    ratios: np.ndarray,
    total_duration: float,
) -> None:
    """Atomically persist stitched motion/whistle curves to .npz inside proxy_dir."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        signature=np.array(signature),
        motion=np.asarray(diffs, dtype=np.float32),
        whistle=np.asarray(ratios, dtype=np.float32),
        total_duration=np.array(float(total_duration), dtype=np.float64),
    )
    os.replace(tmp_path, path)


def detect_set_snap(
    diffs: np.ndarray,
    ratios: np.ndarray,
    fps: int = VIDEO_FPS,
    set_thresh: float = SET_THRESH,
    min_set_sec: float = MIN_SET_SEC,
    burst_ratio: float = BURST_RATIO,
    min_burst: float = MIN_BURST,
    pre_roll: float = PRE_ROLL,
    whistle_thresh: float = WHISTLE_THRESH,
    whistle_tail: float = WHISTLE_TAIL,
) -> list[tuple[float, float, int | None, float, float]]:
    """Exact 1:1 port of detect_set_snap() from test_local_set_snap.py."""
    _ = set_thresh  # preserved in signature for 1:1 parity; reference line 54 checks `base <= 3.5`
    if len(diffs) < fps:
        return []
    smooth = np.convolve(diffs, np.ones(fps) / fps, mode="same")
    n_sec = min(int(len(smooth) / fps), len(ratios)) if len(ratios) > 0 else int(len(smooth) / fps)
    step_frames = max(1, fps // 2)  # 0.5s resolution
    half_vals = np.array(
        [
            np.mean(smooth[i * step_frames : (i + 1) * step_frames])
            for i in range(int(len(smooth) / step_frames))
        ]
    )

    plays: list[tuple[float, float, int | None, float, float]] = []
    i = 4
    min_set_steps = int(min_set_sec * 2)  # 0.5s per step

    while i < len(half_vals) - 4:
        set_window = half_vals[i - min_set_steps : i]
        curr = float(half_vals[i])
        base = float(np.median(set_window))

        if base <= SET_BASE_MAX and curr >= max(min_burst, base * burst_ratio):
            snap_sec = i * 0.5
            start_s = max(0.0, snap_sec - pre_roll)

            w_sec: int | None = None
            for k in range(int(snap_sec) + 2, min(n_sec, int(snap_sec) + 35)):
                if k < len(ratios) and ratios[k] >= whistle_thresh:
                    w_sec = k
                    break

            if w_sec is not None:
                end_s = min(float(n_sec), w_sec + whistle_tail)
            else:
                end_idx = min(len(half_vals) - 1, i + 70)  # 35s cap
                for j in range(i + 6, min(len(half_vals) - 4, i + 70)):
                    if np.all(half_vals[j : j + 4] <= max(2.9, base * 1.2)):
                        end_idx = j + 4
                        break
                end_s = min(float(n_sec), end_idx * 0.5)

            plays.append((round(start_s, 1), round(end_s, 1), w_sec, round(base, 2), round(curr, 2)))
            i = int(end_s * 2) + 2
            continue

        i += 1

    return plays


def detect_plays_from_curves(
    diffs: np.ndarray,
    ratios: np.ndarray,
    total_duration_sec: float | None = None,
    *,
    fps: int = VIDEO_FPS,
) -> list[dict[str, Any]]:
    """Run detect_set_snap() and format candidates into the Stage 2 play dict schema."""
    _ = total_duration_sec  # end clamping uses reference n_sec directly
    raw_plays = detect_set_snap(np.asarray(diffs, dtype=np.float32), np.asarray(ratios, dtype=np.float32), fps=fps)

    results: list[dict[str, Any]] = []
    for s_sec, e_sec, w_sec, base, curr in raw_plays:
        w_det = w_sec is not None
        clip_dur = e_sec - s_sec
        note_tag = "whistle" if w_det else "motion"
        notes = f"[LOCAL Stage 1: {note_tag} {base:.2f}->{curr:.2f}]"
        needs_rev = 0
        if clip_dur > LONG_CLIP_REVIEW_SEC:
            needs_rev = 1
            notes = f"{notes} Long clip (>{int(LONG_CLIP_REVIEW_SEC)}s) - verify boundaries"
        results.append(
            {
                "start_sec": round(float(s_sec), 2),
                "end_sec": round(float(e_sec), 2),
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
                "ai_confidence": 0.8 if w_det else 0.65,
                "whistle_detected": w_det,
                "whistle_sec": float(w_sec) if w_sec is not None else None,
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
    """Run parallel extraction (with v2 .npz caching), continuous stitching, and 1:1 SET->SNAP detection."""
    t0 = time.monotonic()
    hw = _normalize_hwaccel(hwaccel)
    cache_path = Path(cache_dir) / CACHE_FILENAME
    sig = _build_cache_signature(segments, hw)

    cached = load_curves_cache(cache_path, sig)
    cache_hit = cached is not None

    if cached is not None:
        diffs, ratios, total_duration = cached
        logger.info(
            "Local Stage 1: loaded cached curves from %s (diffs=%d @ %dfps, ratios=%ds)",
            cache_path.name,
            len(diffs),
            VIDEO_FPS,
            len(ratios),
        )
    else:
        if cancel_check and cancel_check():
            raise RuntimeError("Local Stage 1 cancelled before feature extraction.")

        eff_workers = _effective_workers(workers, len(segments))
        logger.info(
            "Local Stage 1: extracting motion+whistle features on %d segment(s) with %d worker(s) (hwaccel=%s, fps=%d)",
            len(segments),
            eff_workers,
            hw,
            VIDEO_FPS,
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

        diffs, ratios, total_duration = stitch_segment_curves(ordered_results, fps=VIDEO_FPS)
        save_curves_cache(cache_path, sig, diffs, ratios, total_duration)

    candidates = detect_plays_from_curves(diffs, ratios, total_duration_sec=total_duration, fps=VIDEO_FPS)
    whistle_count = sum(1 for c in candidates if c.get("whistle_detected"))
    motion_fallback_count = len(candidates) - whistle_count
    elapsed_sec = time.monotonic() - t0

    stats = {
        "detector": "local",
        "cache_hit": cache_hit,
        "cache_path": str(cache_path),
        "cache_schema_version": CACHE_SCHEMA_VERSION,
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
