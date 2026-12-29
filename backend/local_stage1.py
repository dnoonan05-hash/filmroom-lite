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
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from backend.config import DEFAULT_LOCAL_STAGE1_HWACCEL, DEFAULT_LOCAL_STAGE1_WORKERS, VALID_LOCAL_STAGE1_HWACCELS
from backend.video import ProxySegment, probe_video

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
WHISTLE_ONLY_THRESH = 2.6
WHISTLE_ONLY_LOOKBACK_SEC = 12.0
WHISTLE_ONLY_MARGIN_SEC = 8.0
WHISTLE_ONLY_COOLDOWN_SEC = 14.0
LONG_CLIP_REVIEW_SEC = 22.0
DEFAULT_SEGMENT_EXTRACT_TIMEOUT_SEC = 60.0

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
    timeout_sec: float = DEFAULT_SEGMENT_EXTRACT_TIMEOUT_SEC,
    cancel_check: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Compute per-frame mean absolute grayscale pixel diff (1:1 with test_local_snaps.py).

    Command (when hwaccel == 'none'):
        ffmpeg -hide_banner -loglevel error -i <seg> -vf fps=5,scale=320:180 -f rawvideo -pix_fmt gray -
    Focuses on the middle 70% vertically in NumPy: [int(height*0.15):int(height*0.85), :].
    """
    seg = Path(segment_path)
    if not seg.is_file() or seg.stat().st_size == 0:
        logger.warning("Local Stage 1 motion extraction skipped missing/empty segment: %s", seg.name)
        return np.zeros(0, dtype=np.float32)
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
        stderr_chunks: list[bytes] = []
        timed_out = threading.Event()
        cancelled = threading.Event()

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    stderr_chunks.append(chunk)
            except Exception:
                pass
            finally:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

        def _on_timeout() -> None:
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()
        timer = threading.Timer(max(1.0, float(timeout_sec)), _on_timeout)
        timer.daemon = True
        timer.start()

        try:
            assert proc.stdout is not None
            while True:
                if cancel_check and cancel_check():
                    cancelled.set()
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    break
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
            timer.cancel()
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                rc = proc.wait(timeout=5.0)
            stderr_thread.join(timeout=2.0)

        err_text = b"".join(stderr_chunks).decode("utf-8", errors="ignore")
        if cancelled.is_set():
            raise RuntimeError(f"Local Stage 1 motion extraction cancelled on {seg.name}.")
        if timed_out.is_set():
            raise TimeoutError(
                f"Local Stage 1 motion extraction timed out after {timeout_sec:.0f}s on {seg.name}."
            )
        return np.array(diffs, dtype=np.float32), rc, err_text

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
    timeout_sec: float = DEFAULT_SEGMENT_EXTRACT_TIMEOUT_SEC,
) -> np.ndarray:
    """Compute 1-second mean/mean FFT whistle ratios (1:1 with test_local_set_snap.py).

    Command:
        ffmpeg -hide_banner -loglevel error -i <seg> -vn -ac 1 -ar 16000 -f s16le -
    Ratio per 1-second bucket:
        mean(spec[2600..4000 Hz]) / (mean(spec[400..2200 Hz]) + 1e-6)
    """
    seg = Path(segment_path)
    if not seg.is_file() or seg.stat().st_size == 0:
        logger.warning("Local Stage 1 audio extraction skipped missing/empty segment: %s", seg.name)
        return np.zeros(0, dtype=np.float32)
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
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(1.0, float(timeout_sec)),
        )
    except subprocess.TimeoutExpired:
        logger.warning("Local Stage 1 audio extraction timed out after %.0fs on %s", timeout_sec, seg.name)
        return np.zeros(0, dtype=np.float32)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore")[-250:].strip()
        logger.warning("Local Stage 1 audio extraction skipped on %s: %s", seg.name, err)
        return np.zeros(0, dtype=np.float32)

    raw = res.stdout
    step = sr  # 1-second output bins (backwards-compatible array length & .npz schema)
    sub_win = max(256, sr // 4)  # 0.25s sub-windows so short 0.3-0.5s whistles aren't diluted 3x
    sig = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(sig) < step:
        return np.zeros(0, dtype=np.float32)
    freqs = np.fft.rfftfreq(sub_win, 1.0 / sr)
    w_mask = (freqs >= 2600) & (freqs <= 4000)
    b_mask = (freqs >= 400) & (freqs <= 2200)
    ratios: list[float] = []
    for i in range(len(sig) // step):
        sec_chunk = sig[i * step : (i + 1) * step]
        peak_ratio = 0.0
        for sub_idx in range(4):
            sub = sec_chunk[sub_idx * sub_win : (sub_idx + 1) * sub_win]
            if len(sub) < sub_win:
                break
            spec = np.abs(np.fft.rfft(sub))
            w = float(np.mean(spec[w_mask]))
            base = float(np.mean(spec[b_mask])) + 1e-6
            r = w / base
            if r > peak_ratio:
                peak_ratio = r
        ratios.append(float(peak_ratio))
    return np.array(ratios, dtype=np.float32)


def _coerce_segment_bounds(seg: ProxySegment | Mapping[str, Any] | Path | str | tuple[Any, ...], fallback_start: float, seg_diffs: np.ndarray, seg_ratios: np.ndarray, fps: int) -> tuple[float, float]:
    """Extract (start_offset_sec, end_offset_sec) from ProxySegment, dict, path, or tuple."""
    if isinstance(seg, ProxySegment):
        s_start = max(0.0, float(seg.start_offset_sec))
        s_end = max(s_start, float(seg.end_offset_sec))
        return s_start, s_end
    if isinstance(seg, Mapping):
        s_start = max(0.0, float(seg.get("start_offset_sec", fallback_start)))
        if seg.get("end_offset_sec") is not None:
            s_end = max(s_start, float(seg["end_offset_sec"]))
        elif seg.get("duration_sec") is not None:
            s_end = s_start + max(0.0, float(seg["duration_sec"]))
        else:
            est_dur = max(len(seg_diffs) / float(max(1, fps)), float(len(seg_ratios)))
            s_end = s_start + est_dur
        return s_start, s_end
    if isinstance(seg, tuple) and len(seg) >= 3:
        s_start = max(0.0, float(seg[1]))
        s_end = max(s_start, float(seg[2]))
        return s_start, s_end
    est_dur = max(len(seg_diffs) / float(max(1, fps)), float(len(seg_ratios)))
    return max(0.0, fallback_start), max(0.0, fallback_start) + est_dur


def stitch_segment_curves(
    segment_curves: Sequence[tuple[ProxySegment | Mapping[str, Any] | Path | str | tuple[Any, ...], np.ndarray, np.ndarray]],
    *,
    fps: int = VIDEO_FPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Stitch per-segment 5fps frame diffs and 1s whistle ratios onto one continuous game timeline.

    Accepts ``(ProxySegment, diffs, ratios)`` tuples (canonical) and also handles dict metadata
    (``start_offset_sec`` / ``end_offset_sec`` or ``duration_sec``) or raw paths sequentially.
    Uses the interior-most segment observation across overlap windows to avoid seek/edge artifacts.
    """
    if not segment_curves:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0

    normalized: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    cursor = 0.0
    for seg, seg_diffs, seg_ratios in segment_curves:
        d_arr = np.asarray(seg_diffs, dtype=np.float32) if seg_diffs is not None else np.zeros(0, dtype=np.float32)
        w_arr = np.asarray(seg_ratios, dtype=np.float32) if seg_ratios is not None else np.zeros(0, dtype=np.float32)
        s_start, s_end = _coerce_segment_bounds(seg, cursor, d_arr, w_arr, fps)
        cursor = max(cursor, s_end)
        normalized.append((s_start, s_end, d_arr, w_arr))

    total_duration = max((s_end for _, s_end, _, _ in normalized), default=0.0)
    if total_duration <= 0.0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0

    motion_len = max(1, int(math.ceil(total_duration * fps)))
    whistle_len = max(1, int(math.ceil(total_duration)))

    motion_out = np.zeros(motion_len, dtype=np.float32)
    motion_best_edge_dist = np.full(motion_len, -1.0, dtype=np.float32)
    whistle_out = np.zeros(whistle_len, dtype=np.float32)
    whistle_best_edge_dist = np.full(whistle_len, -1.0, dtype=np.float32)
    has_any_audio = False

    for seg_start, seg_end, seg_diffs, seg_ratios in normalized:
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


def stitch_segment_paths(
    segments: Sequence[ProxySegment | Path | str | tuple[Path | str, float, float] | Mapping[str, Any]],
    *,
    fps: int = VIDEO_FPS,
    hwaccel: str = DEFAULT_LOCAL_STAGE1_HWACCEL,
    workers: int = DEFAULT_LOCAL_STAGE1_WORKERS,
    overlap_seconds: float = 0.0,
    motion_extractor: Callable[..., np.ndarray] = extract_segment_motion_curve,
    whistle_extractor: Callable[..., np.ndarray] = extract_segment_whistle_curve,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convenience helper for CLI/ad-hoc callers: extract and stitch curves from raw paths or ProxySegments."""
    resolved: list[ProxySegment] = []
    cursor = 0.0
    for idx, item in enumerate(segments):
        if isinstance(item, ProxySegment):
            resolved.append(item)
            cursor = max(cursor, float(item.end_offset_sec))
            continue
        if isinstance(item, Mapping):
            p = Path(str(item["path"]))
            s_start = float(item.get("start_offset_sec", cursor))
            if item.get("end_offset_sec") is not None:
                s_end = float(item["end_offset_sec"])
            elif item.get("duration_sec") is not None:
                s_end = s_start + float(item["duration_sec"])
            else:
                s_end = s_start + (float(probe_video(p).duration_sec) if p.is_file() else 0.0)
            size_b = int(item.get("size_bytes") or (p.stat().st_size if p.is_file() else 0))
            resolved.append(ProxySegment(index=idx, path=p, start_offset_sec=s_start, end_offset_sec=s_end, size_bytes=size_b))
            cursor = max(cursor, s_end - max(0.0, float(overlap_seconds)))
            continue
        if isinstance(item, tuple) and len(item) >= 3:
            p = Path(str(item[0]))
            s_start, s_end = float(item[1]), float(item[2])
            size_b = p.stat().st_size if p.is_file() else 0
            resolved.append(ProxySegment(index=idx, path=p, start_offset_sec=s_start, end_offset_sec=s_end, size_bytes=size_b))
            cursor = max(cursor, s_end)
            continue
        p = Path(str(item))
        dur = float(probe_video(p).duration_sec) if p.is_file() else 0.0
        s_start = cursor
        s_end = s_start + dur
        size_b = p.stat().st_size if p.is_file() else 0
        resolved.append(ProxySegment(index=idx, path=p, start_offset_sec=s_start, end_offset_sec=s_end, size_bytes=size_b))
        cursor = max(cursor, s_end - max(0.0, float(overlap_seconds)))

    if not resolved:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0

    hw = _normalize_hwaccel(hwaccel)
    eff_workers = _effective_workers(workers, len(resolved))

    def _run_one(seg: ProxySegment) -> tuple[ProxySegment, np.ndarray, np.ndarray]:
        return seg, motion_extractor(Path(seg.path), hwaccel=hw), whistle_extractor(Path(seg.path))

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        ordered = list(pool.map(_run_one, resolved))
    return stitch_segment_curves(ordered, fps=fps)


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
    set_thresh: float = SET_BASE_MAX,
    min_set_sec: float = MIN_SET_SEC,
    burst_ratio: float = BURST_RATIO,
    min_burst: float = MIN_BURST,
    pre_roll: float = PRE_ROLL,
    whistle_thresh: float = WHISTLE_THRESH,
    whistle_tail: float = WHISTLE_TAIL,
    *,
    legacy_quirk_mode: bool = False,
) -> list[tuple[float, float, int | None, float, float]]:
    """Detect SET -> SNAP play windows from 5fps motion diffs and 1s whistle ratios.

    By default (``legacy_quirk_mode=False``), step-to-second conversion uses the true
    ``step_sec = step_frames / float(fps)`` (0.4s at fps=5 with step_frames=2), fixing
    the 1.25x clock drift present in ``test_local_set_snap.py`` (where ``fps // 2 = 2``
    was multiplied by ``0.5``). Pass ``legacy_quirk_mode=True`` only when verifying
    bit-for-bit parity against the standalone reference script.
    """
    if len(diffs) < fps:
        return []
    smooth = np.convolve(diffs, np.ones(fps) / fps, mode="same")
    n_sec = min(int(len(smooth) / fps), len(ratios)) if len(ratios) > 0 else int(len(smooth) / fps)
    step_frames = max(1, fps // 2)
    step_sec = 0.5 if legacy_quirk_mode else (float(step_frames) / float(fps))
    half_vals = np.array(
        [
            np.mean(smooth[i * step_frames : (i + 1) * step_frames])
            for i in range(int(len(smooth) / step_frames))
        ]
    )

    plays: list[tuple[float, float, int | None, float, float]] = []
    if legacy_quirk_mode:
        effective_set_max = SET_BASE_MAX
        i = 4
        min_set_steps = max(1, int(min_set_sec * 2))
        calm_steps = 4
        calm_start_off = 6
        max_play_steps = 70
        cooldown_steps = 2
    else:
        effective_set_max = float(set_thresh)
        min_set_steps = max(1, int(round(min_set_sec / step_sec)))
        i = max(min_set_steps, int(round(2.0 / step_sec)))
        calm_steps = max(1, int(round(2.0 / step_sec)))
        calm_start_off = max(1, int(round(3.0 / step_sec)))
        max_play_steps = max(calm_steps + 1, int(round(35.0 / step_sec)))
        cooldown_steps = max(1, int(round(1.0 / step_sec)))

    while i < len(half_vals) - calm_steps:
        set_window = half_vals[i - min_set_steps : i]
        curr = float(half_vals[i])
        base = float(np.median(set_window))

        if base <= effective_set_max and curr >= max(min_burst, base * burst_ratio):
            snap_sec = i * step_sec
            start_s = max(0.0, snap_sec - pre_roll)

            w_sec: int | None = None
            for k in range(int(snap_sec) + 2, min(n_sec, int(snap_sec) + 35)):
                if k < len(ratios) and ratios[k] >= whistle_thresh:
                    w_sec = k
                    break

            if w_sec is not None:
                end_s = min(float(n_sec), w_sec + whistle_tail)
            else:
                end_idx = min(len(half_vals) - 1, i + max_play_steps)  # 35s cap
                for j in range(i + calm_start_off, min(len(half_vals) - calm_steps, i + max_play_steps)):
                    if np.all(half_vals[j : j + calm_steps] <= max(2.9, base * 1.2)):
                        end_idx = j + calm_steps
                        break
                end_s = min(float(n_sec), end_idx * step_sec)

            plays.append((round(start_s, 1), round(end_s, 1), w_sec, round(base, 2), round(curr, 2)))
            if legacy_quirk_mode:
                i = int(end_s * 2) + cooldown_steps
            elif w_sec is None:
                # Motion-only clip ended via calm (often a huddle break settling at the LOS right before a real snap).
                # Rewind into the calm window so those quiet frames immediately serve as the SET baseline for the snap!
                i = max(i + min_set_steps + 1, int(round(end_s / step_sec)) - min_set_steps)
            else:
                i = int(round(end_s / step_sec)) + cooldown_steps
            continue

        i += 1

    # Orphan-whistle fallback recovery (disabled in legacy_quirk_mode for bit-for-bit reference parity):
    # Catches hurry-up snaps, WR-motion snaps, or camera-pan plays where base > SET_BASE_MAX skipped
    # the motion burst detector even though a loud referee whistle blew at play end.
    if not legacy_quirk_mode and len(ratios) > 0:
        max_w = min(n_sec, len(ratios))
        # Collect uncovered whistle candidates, then select the peak ratio per cooldown cluster
        raw_orphans: list[tuple[int, float]] = []
        for w in range(2, max_w):
            w_val = float(ratios[w])
            if w_val < WHISTLE_ONLY_THRESH:
                continue
            covered = any(
                (ps - WHISTLE_ONLY_MARGIN_SEC) <= w <= (pe + WHISTLE_ONLY_MARGIN_SEC)
                for ps, pe, _, _, _ in plays
            )
            if not covered:
                raw_orphans.append((w, w_val))

        # Cluster consecutive/nearby orphan whistles within WHISTLE_ONLY_COOLDOWN_SEC and pick the peak in each cluster
        clustered_peaks: list[tuple[int, float]] = []
        cluster: list[tuple[int, float]] = []
        for w, w_val in raw_orphans:
            if not cluster or (w - cluster[0][0]) < WHISTLE_ONLY_COOLDOWN_SEC:
                cluster.append((w, w_val))
            else:
                clustered_peaks.append(max(cluster, key=lambda x: x[1]))
                cluster = [(w, w_val)]
        if cluster:
            clustered_peaks.append(max(cluster, key=lambda x: x[1]))

        orphan_plays: list[tuple[float, float, int | None, float, float]] = []
        for w, w_val in clustered_peaks:
            o_start = max(0.0, float(w) - WHISTLE_ONLY_LOOKBACK_SEC)
            # Clamp start so orphan window never overlaps an earlier play
            prev_ends = [pe for _, pe, _, _, _ in (plays + orphan_plays) if pe <= float(w)]
            if prev_ends:
                o_start = max(o_start, max(prev_ends))
            o_end = min(float(n_sec), float(w) + whistle_tail)
            # Clamp end so orphan window never overlaps a subsequent play
            next_starts = [ps for ps, _, _, _, _ in plays if ps >= float(w)]
            if next_starts:
                o_end = min(o_end, min(next_starts))
            o_start = round(o_start, 1)
            o_end = round(o_end, 1)
            if (o_end - o_start) >= 3.0:
                # Sentinel base=-1.0 distinguishes whistle-only candidates from motion plays with base==0.0
                orphan_plays.append((o_start, o_end, w, -1.0, round(w_val, 2)))
        if orphan_plays:
            plays = sorted(plays + orphan_plays, key=lambda x: x[0])

    return plays


def detect_plays_from_curves(
    diffs: np.ndarray,
    ratios: np.ndarray,
    total_duration_sec: float | None = None,
    *,
    fps: int = VIDEO_FPS,
    legacy_quirk_mode: bool = False,
) -> list[dict[str, Any]]:
    """Run detect_set_snap() and format candidates into the Stage 2 play dict schema."""
    _ = total_duration_sec  # end clamping uses reference n_sec directly
    raw_plays = detect_set_snap(
        np.asarray(diffs, dtype=np.float32),
        np.asarray(ratios, dtype=np.float32),
        fps=fps,
        legacy_quirk_mode=legacy_quirk_mode,
    )

    results: list[dict[str, Any]] = []
    for s_sec, e_sec, w_sec, base, curr in raw_plays:
        w_det = w_sec is not None
        clip_dur = e_sec - s_sec
        note_tag = "whistle-only" if (w_det and base < 0.0) else ("whistle" if w_det else "motion")
        notes = (
            f"[LOCAL Stage 1: whistle-only ratio={curr:.2f}]"
            if note_tag == "whistle-only"
            else f"[LOCAL Stage 1: {note_tag} {base:.2f}->{curr:.2f}]"
        )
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
    progress_cb: Callable[[int, int, str, float], None] | None = None,
    motion_extractor: Callable[..., np.ndarray] = extract_segment_motion_curve,
    whistle_extractor: Callable[[Path], np.ndarray] = extract_segment_whistle_curve,
    legacy_quirk_mode: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run parallel extraction (with v2 .npz caching), continuous stitching, and SET->SNAP detection."""
    import inspect
    from concurrent.futures import as_completed

    t0 = time.monotonic()
    hw = _normalize_hwaccel(hwaccel)
    total_segs = len(segments)
    cache_path = Path(cache_dir) / CACHE_FILENAME
    sig = _build_cache_signature(segments, hw)

    cached = load_curves_cache(cache_path, sig)
    cache_hit = cached is not None

    if cached is not None:
        diffs, ratios, total_duration = cached
        logger.info(
            "Local Stage 1: loaded cached curves from %s (diffs=%d @ %dfps, ratios=%ds, dur=%.1fs)",
            cache_path.name,
            len(diffs),
            VIDEO_FPS,
            len(ratios),
            total_duration,
        )
        if progress_cb and total_segs > 0:
            progress_cb(total_segs, total_segs, cache_path.name, time.monotonic() - t0)
    else:
        if cancel_check and cancel_check():
            raise RuntimeError("Local Stage 1 cancelled before feature extraction.")

        if total_segs == 0:
            diffs = np.zeros(0, dtype=np.float32)
            ratios = np.zeros(0, dtype=np.float32)
            total_duration = 0.0
            logger.warning("Local Stage 1: received 0 segments — returning 0 candidates.")
        else:
            eff_workers = _effective_workers(workers, total_segs)
            m_params = inspect.signature(motion_extractor).parameters
            m_accepts_cancel = "cancel_check" in m_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in m_params.values()
            )
            logger.info(
                "Local Stage 1: extracting motion+whistle features on %d segment(s) with %d worker(s) (hwaccel=%s, fps=%d)",
                total_segs,
                eff_workers,
                hw,
                VIDEO_FPS,
            )

            done_lock = threading.Lock()
            done_count = 0

            def _extract_one(pos: int, seg: ProxySegment) -> tuple[int, ProxySegment, np.ndarray, np.ndarray, float]:
                nonlocal done_count
                if cancel_check and cancel_check():
                    raise RuntimeError("Local Stage 1 cancelled during feature extraction.")
                seg_path = Path(seg.path)
                t_seg = time.monotonic()
                logger.info(
                    "Local Stage 1 seg %d/%d (%s, %.0fs–%.0fs): starting motion+whistle extraction...",
                    pos + 1,
                    total_segs,
                    seg_path.name,
                    float(seg.start_offset_sec),
                    float(seg.end_offset_sec),
                )
                m_kw: dict[str, Any] = {"hwaccel": hw}
                if m_accepts_cancel and cancel_check is not None:
                    m_kw["cancel_check"] = cancel_check
                m_curve = motion_extractor(seg_path, **m_kw)
                w_curve = whistle_extractor(seg_path)
                seg_elapsed = time.monotonic() - t_seg
                if len(m_curve) == 0:
                    logger.warning(
                        "Local Stage 1 seg %d/%d (%s): empty motion curve after %.2fs",
                        pos + 1,
                        total_segs,
                        seg_path.name,
                        seg_elapsed,
                    )
                if len(w_curve) == 0:
                    logger.warning(
                        "Local Stage 1 seg %d/%d (%s): no audio/whistle buckets extracted (%.2fs) — motion-only fallback for this segment",
                        pos + 1,
                        total_segs,
                        seg_path.name,
                        seg_elapsed,
                    )
                logger.info(
                    "Local Stage 1 seg %d/%d (%s) done in %.2fs (motion=%d frames, whistle=%d s)",
                    pos + 1,
                    total_segs,
                    seg_path.name,
                    seg_elapsed,
                    len(m_curve),
                    len(w_curve),
                )
                with done_lock:
                    done_count += 1
                    cur_done = done_count
                if progress_cb:
                    progress_cb(cur_done, total_segs, seg_path.name, time.monotonic() - t0)
                return pos, seg, m_curve, w_curve, seg_elapsed

            indexed_results: list[tuple[int, ProxySegment, np.ndarray, np.ndarray, float]] = []
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futures = [pool.submit(_extract_one, idx, seg) for idx, seg in enumerate(segments)]
                for fut in as_completed(futures):
                    indexed_results.append(fut.result())

            indexed_results.sort(key=lambda item: item[0])
            ordered_results = [(seg, m_curve, w_curve) for _, seg, m_curve, w_curve, _ in indexed_results]
            diffs, ratios, total_duration = stitch_segment_curves(ordered_results, fps=VIDEO_FPS)
            if total_duration > 0.0:
                save_curves_cache(cache_path, sig, diffs, ratios, total_duration)

    candidates = detect_plays_from_curves(
        diffs,
        ratios,
        total_duration_sec=total_duration,
        fps=VIDEO_FPS,
        legacy_quirk_mode=legacy_quirk_mode,
    )
    whistle_count = sum(1 for c in candidates if c.get("whistle_detected"))
    motion_fallback_count = len(candidates) - whistle_count
    elapsed_sec = time.monotonic() - t0

    stats = {
        "detector": "local",
        "cache_hit": cache_hit,
        "cache_path": str(cache_path),
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "elapsed_sec": round(elapsed_sec, 3),
        "segment_count": total_segs,
        "total_duration_sec": round(total_duration, 2),
        "motion_frames": int(len(diffs)),
        "whistle_seconds": int(len(ratios)),
        "candidate_count": len(candidates),
        "whistle_trimmed_count": whistle_count,
        "motion_fallback_count": motion_fallback_count,
        "hwaccel": hw,
        "legacy_quirk_mode": legacy_quirk_mode,
    }
    logger.info(
        "Local Stage 1 complete in %.2fs (cache_hit=%s, motion=%d frames, whistle=%d s, candidates=%d, whistle_trimmed=%d, motion_fallback=%d, hwaccel=%s)",
        elapsed_sec,
        cache_hit,
        len(diffs),
        len(ratios),
        len(candidates),
        whistle_count,
        motion_fallback_count,
        hw,
    )
    return candidates, stats
