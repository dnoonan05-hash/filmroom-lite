"""FFmpeg / FFprobe video utilities, HTTP Range streaming, and 5-minute proxy builder."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from fastapi import HTTPException
from fastapi.responses import StreamingResponse


@dataclass
class VideoMeta:
    duration_sec: float
    width: int
    height: int
    fps: float
    size_bytes: int


@dataclass
class ProxySegment:
    index: int
    path: Path
    start_offset_sec: float
    end_offset_sec: float
    size_bytes: int


def ensure_ffmpeg_installed() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be installed and on PATH.")


def probe_video(video_path: Path) -> VideoMeta:
    ensure_ffmpeg_installed()
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout or "{}")
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or path.stat().st_size)

    width = 0
    height = 0
    fps = 0.0
    for st in info.get("streams", []):
        if st.get("codec_type") == "video":
            width = int(st.get("width") or 0)
            height = int(st.get("height") or 0)
            rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
            try:
                num, den = rate.split("/")
                fps = float(num) / float(den) if float(den) else 0.0
            except Exception:
                fps = 0.0
            if not duration and st.get("duration"):
                duration = float(st["duration"])
            break

    return VideoMeta(
        duration_sec=round(duration, 2),
        width=width,
        height=height,
        fps=round(fps, 2),
        size_bytes=size_bytes,
    )


def slice_play_clip(
    source_video: Path,
    start_sec: float,
    end_sec: float,
    output_path: Path,
    accurate: bool = False,
) -> Path:
    """Slice a single snap-to-whistle clip sequentially using fast lossless stream copy.

    Places `-ss` before `-i` for fast input seeking on large Veo MP4s and uses
    `-c copy -avoid_negative_ts make_zero -movflags +faststart` to preserve full
    original resolution/quality with near-zero CPU load. Falls back to re-encoding
    (`-c:v libx264 -preset veryfast -crf 20 -c:a copy`, preserving original resolution)
    only if stream copy fails or `accurate=True` is explicitly requested.
    """
    import logging
    import time

    log = logging.getLogger(__name__)
    ensure_ffmpeg_installed()
    src = Path(source_video)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.5, float(end_sec) - float(start_sec))
    seek_start = max(0.0, float(start_sec))
    t0 = time.monotonic()

    if not accurate:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{seek_start:.2f}",
            "-i",
            str(src),
            "-t",
            f"{duration:.2f}",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out.is_file() and out.stat().st_size > 0:
            log.info(
                "Sliced clip %s via stream copy (-c copy) in %.2fs (%.2fs–%.2fs)",
                out.name,
                time.monotonic() - t0,
                seek_start,
                seek_start + duration,
            )
            return out
        log.warning(
            "Stream copy failed for %s (rc=%s), falling back to libx264 veryfast crf 20: %s",
            out.name,
            res.returncode,
            (res.stderr or "")[-200:],
        )

    # Fallback re-encode preserving original resolution with veryfast crf 20 and audio copy
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{seek_start:.2f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-c:a",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        cmd_aac = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{seek_start:.2f}",
            "-i",
            str(src),
            "-t",
            f"{duration:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out),
        ]
        res2 = subprocess.run(cmd_aac, capture_output=True, text=True)
        if res2.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg clip slice failed: {(res2.stderr or res.stderr)[-400:]}")
    log.info(
        "Sliced clip %s via fallback re-encode (crf 20) in %.2fs (%.2fs–%.2fs)",
        out.name,
        time.monotonic() - t0,
        seek_start,
        seek_start + duration,
    )
    return out


def compute_segment_windows(
    duration_sec: float,
    segment_seconds: int = 120,
    overlap_seconds: int = 15,
) -> list[tuple[float, float]]:
    """Compute [start, end] windows of segment_seconds (default 2m / 120s) with tail overlap."""
    if duration_sec <= 0:
        return [(0.0, 0.0)]
    if duration_sec <= segment_seconds:
        return [(0.0, round(duration_sec, 2))]

    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_sec:
        end = min(duration_sec, start + segment_seconds + overlap_seconds)
        windows.append((round(start, 2), round(end, 2)))
        if start + segment_seconds >= duration_sec:
            break
        start += segment_seconds
    return windows


def create_proxy_segments(
    source_video: Path,
    output_dir: Path,
    segment_seconds: int = 900,
    overlap_seconds: int = 15,
    height: int = 720,
    fps: int = 5,
    video_bitrate: str = "900k",
    progress_cb: Any = None,
    reuse_existing: bool = True,
    max_duration_sec: float | None = None,
) -> list[ProxySegment]:
    """Create lightweight 720p/5fps (~900kbps) proxy segments for Gemini Files API, reusing valid cached segments on disk."""
    ensure_ffmpeg_installed()
    src = Path(source_video)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap_sec = float(max_duration_sec) if (max_duration_sec is not None and float(max_duration_sec) > 0) else None
    src_stat = src.stat()
    expected_meta: dict[str, Any] = {
        "source_path": str(src.resolve()),
        "source_size": int(src_stat.st_size),
        "source_mtime_ns": int(src_stat.st_mtime_ns),
        "segment_seconds": int(segment_seconds),
        "overlap_seconds": int(overlap_seconds),
        "height": int(height),
        "fps": int(fps),
        "video_bitrate": str(video_bitrate),
    }
    if cap_sec is not None:
        expected_meta["max_duration_sec"] = round(cap_sec, 2)
    meta_path = out_dir / ".proxy_meta.json"
    cache_valid = False
    if reuse_existing and meta_path.is_file():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cache_valid = existing_meta == expected_meta
        except Exception:
            cache_valid = False
    if not cache_valid:
        for stale in out_dir.glob("proxy_seg_*.mp4"):
            stale.unlink(missing_ok=True)
        meta_path.write_text(json.dumps(expected_meta), encoding="utf-8")

    meta = probe_video(src)
    effective_duration = min(meta.duration_sec, cap_sec) if cap_sec is not None else meta.duration_sec
    windows = compute_segment_windows(effective_duration, segment_seconds, overlap_seconds)
    total_windows = len(windows)
    segments: list[ProxySegment] = []

    vf = f"scale=-2:'min(ih,{int(height)})',fps={int(fps)}"
    for idx, (win_start, win_end) in enumerate(windows):
        seg_dur = max(1.0, win_end - win_start)
        seg_path = out_dir / f"proxy_seg_{idx:03d}.mp4"

        reused = False
        if reuse_existing and cache_valid and seg_path.is_file() and seg_path.stat().st_size > 1024:
            try:
                seg_meta = probe_video(seg_path)
                if seg_meta.duration_sec >= max(0.5, min(seg_dur * 0.5, 2.0)):
                    reused = True
            except Exception:
                reused = False

        if not reused:
            if progress_cb:
                progress_cb(idx + 1, total_windows, win_start, win_end, False)
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{win_start:.2f}",
                "-i",
                str(src),
                "-t",
                f"{seg_dur:.2f}",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-b:v",
                video_bitrate,
                "-maxrate",
                "1100k",
                "-bufsize",
                "1800k",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "1",
                "-b:a",
                "32k",
                "-movflags",
                "+faststart",
                str(seg_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg proxy generation failed on segment {idx}: {res.stderr[-400:]}")

        segments.append(
            ProxySegment(
                index=idx,
                path=seg_path,
                start_offset_sec=win_start,
                end_offset_sec=win_end,
                size_bytes=seg_path.stat().st_size,
            )
        )
        if progress_cb:
            progress_cb(idx + 1, total_windows, win_start, win_end, True)
    return segments


def cleanup_proxy_dir(proxy_dir: Path) -> int:
    """Delete all temporary proxy segments and remove the temporary directory."""
    p = Path(proxy_dir)
    if not p.exists():
        return 0
    bytes_freed = 0
    for child in p.rglob("*"):
        if child.is_file():
            try:
                bytes_freed += child.stat().st_size
            except OSError:
                pass
    shutil.rmtree(p, ignore_errors=True)
    return bytes_freed


def concatenate_clips_to_reel(
    clip_entries: list[tuple[int, Path]],
    output_path: Path,
    *,
    allow_reencode: bool = False,
    timeout_sec: int = 45,
) -> list[dict[str, Any]]:
    """Concatenate a batch of sliced play clips into a temporary mini-reel with ffmpeg.

    Uses fast lossless stream copy (`-c copy -avoid_negative_ts make_zero -movflags +faststart`)
    with NO re-encoding by default so mini-reel creation finishes in <1 second without
    stalling low-CPU hosts.
    """
    import logging
    import time

    log = logging.getLogger(__name__)
    ensure_ffmpeg_installed()
    if not clip_entries:
        raise ValueError("clip_entries must contain at least one play clip.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    manifest: list[dict[str, Any]] = []
    cursor = 0.0
    list_lines: list[str] = []

    for play_id, clip_path in clip_entries:
        p = Path(clip_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Play clip not found for play_id={play_id}: {p}")
        meta = probe_video(p)
        dur = max(0.5, float(meta.duration_sec or 0.0))
        manifest.append(
            {
                "play_id": int(play_id),
                "clip_path": p,
                "reel_start_sec": round(cursor, 2),
                "reel_end_sec": round(cursor + dur, 2),
                "duration_sec": round(dur, 2),
            }
        )
        cursor += dur
        escaped = str(p).replace("'", "'\\''")
        list_lines.append(f"file '{escaped}'")

    # Single-clip batch: direct copy without unnecessary re-muxing
    if len(clip_entries) == 1:
        shutil.copy2(manifest[0]["clip_path"], out)
        log.info(
            "Mini-reel %s ready (single clip copy) in %.2fs (%.2f MB)",
            out.name,
            time.monotonic() - t0,
            out.stat().st_size / (1024 * 1024),
        )
        return manifest

    concat_list_path = out.with_suffix(".concat.txt")
    concat_list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    try:
        copy_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out),
        ]
        res = subprocess.run(copy_cmd, capture_output=True, text=True, timeout=timeout_sec)
        if res.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            if not allow_reencode:
                raise RuntimeError(
                    f"ffmpeg stream-copy mini-reel concat failed (rc={res.returncode}): {(res.stderr or '')[-400:]}"
                )
            reencode_cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
                str(out),
            ]
            res2 = subprocess.run(reencode_cmd, capture_output=True, text=True, timeout=max(90, timeout_sec))
            if res2.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg batch concat failed: {(res2.stderr or '')[-400:]}")
        log.info(
            "Mini-reel %s concatenated (%d clips, -c copy) in %.2fs (%.2f MB, total %.2fs video)",
            out.name,
            len(clip_entries),
            time.monotonic() - t0,
            out.stat().st_size / (1024 * 1024),
            cursor,
        )
    finally:
        concat_list_path.unlink(missing_ok=True)

    return manifest


def is_managed_video(video_path: Path, videos_dir: Path) -> bool:
    """Return True if video_path resides strictly inside data/videos/."""
    try:
        resolved_video = Path(video_path).resolve()
        resolved_dir = Path(videos_dir).resolve()
        resolved_video.relative_to(resolved_dir)
        return True
    except ValueError:
        return False


def delete_raw_video_file(video_path: Path, videos_dir: Path) -> tuple[bool, int]:
    """Delete a managed raw full-game MP4 inside data/videos/. Returns (deleted, bytes_freed)."""
    vp = Path(video_path)
    if not vp.is_file():
        return False, 0
    if not is_managed_video(vp, videos_dir):
        raise PermissionError(
            "Refusing to delete external video path outside data/videos/. "
            "Only managed uploaded/synced videos inside data/videos/ can be deleted from the UI."
        )
    size = vp.stat().st_size
    vp.unlink()
    return True, size


def _find_font_file() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


def generate_demo_video(output_path: Path, duration_sec: int = 60) -> VideoMeta:
    """Generate a playable 60-second synthetic American football demo video via ffmpeg."""
    ensure_ffmpeg_installed()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Turf green 1280x720 field with yard lines, hash marks, moving play markers, and scoreboard HUD
    filters = [
        "drawbox=x=0:y=80:w=1280:h=5:color=white@0.85:t=fill",
        "drawbox=x=0:y=660:w=1280:h=5:color=white@0.85:t=fill",
        "drawbox=x=256:y=80:w=3:h=580:color=white@0.7:t=fill",
        "drawbox=x=512:y=80:w=4:h=580:color=0x38BDF8@0.85:t=fill",
        "drawbox=x=640:y=80:w=4:h=580:color=white@0.85:t=fill",
        "drawbox=x=768:y=80:w=4:h=580:color=0xFACC15@0.9:t=fill",
        "drawbox=x=1024:y=80:w=3:h=580:color=white@0.7:t=fill",
        "drawbox=x=0:y=260:w=1280:h=2:color=white@0.35:t=fill",
        "drawbox=x=0:y=480:w=1280:h=2:color=white@0.35:t=fill",
        "drawbox=x=0:y=0:w=1280:h=66:color=0x0B1117@0.95:t=fill",
        "drawbox=x=0:y=64:w=1280:h=2:color=0x22C55E@0.85:t=fill",
        "drawbox=x='480+mod(t*72,420)':y='335+sin(t*2.4)*95':w=28:h=28:color=0xF59E0B@0.95:t=fill",
        "drawbox=x='540+mod(t*50,300)':y='375+sin(t*1.5)*80':w=22:h=22:color=0xEF4444@0.9:t=fill",
    ]

    font = _find_font_file()
    if font:
        esc_font = font.replace(":", r"\:")
        filters.extend(
            [
                f"drawtext=fontfile='{esc_font}':text='WESTLAKE 21  |  OAKRIDGE 14  |  VEO CAM DEMO':x=28:y=20:fontsize=24:fontcolor=white",
                f"drawtext=fontfile='{esc_font}':text='TIME\\: %{{pts\\:hms}}':x=960:y=20:fontsize=24:fontcolor=0x22C55E",
            ]
        )

    vf = ",".join(filters)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x164E29:s=1280x720:r=12:d={int(duration_sec)}",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=channel_layout=mono:sample_rate=44100:d={int(duration_sec)}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "32k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to generate demo video: {res.stderr[-500:]}")
    return probe_video(out)


def build_range_response(file_path: Path, range_header: str | None) -> StreamingResponse:
    """Serve an MP4 file with HTTP 206 Partial Content support for instant video seeking."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found on disk.")

    file_size = path.stat().st_size
    chunk_size = 512 * 1024

    def iter_file(start: int, length: int) -> Iterator[bytes]:
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    if not range_header:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "no-cache",
        }
        return StreamingResponse(iter_file(0, file_size), media_type="video/mp4", headers=headers)

    if not range_header.startswith("bytes="):
        raise HTTPException(status_code=416, detail="Invalid Range header")

    byte_range = range_header[6:].split(",")[0].strip()
    start_str, _, end_str = byte_range.partition("-")
    try:
        if start_str == "":
            suffix = int(end_str)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
    except ValueError as exc:
        raise HTTPException(status_code=416, detail="Malformed Range header") from exc

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(
        iter_file(start, content_length),
        status_code=206,
        media_type="video/mp4",
        headers=headers,
    )
