#!/usr/bin/env python3
"""
Standalone local Stage 1 snap detector trial (zero API cost).
Uses ffmpeg to pipe a low-res grayscale 5fps stream into numpy/OpenCV-free
frame-differencing to find: quiet pre-snap window -> sudden motion burst.
"""
import argparse
import os
import sqlite3
import subprocess
import numpy as np


def find_game_video(db_path: str, game_id: int) -> str:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM games WHERE id = ?", (game_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        raise ValueError(f"game_id={game_id} not found in {db_path}")
    for col in ("video_path", "local_video_path", "file_path", "mp4_path"):
        if col in row.keys() and row[col]:
            return row[col]
    raise KeyError(f"Could not find video path column in games table: {row.keys()}")


def compute_motion_curve(video_path: str, duration_sec: int, fps: int = 5, width: int = 320, height: int = 180):
    """Stream raw gray frames from ffmpeg and compute mean absolute pixel diff per frame."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", video_path,
        "-t", str(duration_sec),
        "-vf", f"fps={fps},scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_size = width * height
    prev = None
    diffs = []

    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            if prev is not None:
                # Focus on middle 70% vertically to ignore scoreboard/sky/sideline noise
                f2d = frame.reshape((height, width))[int(height * 0.15):int(height * 0.85), :]
                p2d = prev.reshape((height, width))[int(height * 0.15):int(height * 0.85), :]
                diff = np.mean(np.abs(f2d - p2d))
                diffs.append(float(diff))
            prev = frame
    finally:
        proc.stdout.close()
        proc.wait()

    return np.array(diffs, dtype=np.float32)


def detect_plays(diffs: np.ndarray, fps: int = 5, pre_roll: float = 2.0, post_roll: float = 2.0):
    """Detect quiet -> burst transitions and merge into candidate play windows."""
    if len(diffs) < fps * 5:
        return []

    # Smooth over 1 second to suppress single-frame glitches
    kernel = np.ones(fps) / fps
    smooth = np.convolve(diffs, kernel, mode="same")

    # Adaptive thresholds based on the 10-minute sample itself
    quiet_thresh = np.percentile(smooth, 40)
    active_thresh = np.percentile(smooth, 82)

    print(f"Motion stats -> min: {smooth.min():.2f}, p40(quiet): {quiet_thresh:.2f}, "
          f"p72(active): {active_thresh:.2f}, max: {smooth.max():.2f}")

    in_play = False
    quiet_count = 0
    plays = []
    start_idx = 0
    min_play_frames = int(3.0 * fps)      # at least 3s of action
    max_quiet_gap = int(1.2 * fps)        # end play after 2.5s of calm

    for i, val in enumerate(smooth):
        if not in_play:
            if val >= active_thresh:
                in_play = True
                start_idx = i
                quiet_count = 0
        else:
            if val <= quiet_thresh:
                quiet_count += 1
                if quiet_count >= max_quiet_gap:
                    end_idx = i - quiet_count
                    if (end_idx - start_idx) >= min_play_frames:
                        s_sec = max(0.0, (start_idx / fps) - pre_roll)
                        e_sec = (end_idx / fps) + post_roll
                        plays.append((round(s_sec, 1), round(e_sec, 1)))
                    in_play = False
                    quiet_count = 0
            else:
                quiet_count = 0

    if in_play:
        end_idx = len(smooth) - 1
        if (end_idx - start_idx) >= min_play_frames:
            plays.append((round(max(0.0, (start_idx / fps) - pre_roll), 1),
                          round((end_idx / fps) + post_roll, 1)))

    # Merge windows that overlap or sit within 4 seconds of each other
    merged = []
    for s, e in plays:
        if merged and s <= merged[-1][1] + 1.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="/root/filmroom-lite/data/filmroom.db")
    parser.add_argument("--game-id", type=int, default=4)
    parser.add_argument("--video", default="", help="Override MP4 path directly")
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()

    video_path = args.video or find_game_video(args.db, args.game_id)
    print(f"Analyzing first {args.seconds}s of: {video_path}")
    diffs = compute_motion_curve(video_path, duration_sec=args.seconds, fps=5)
    plays = detect_plays(diffs, fps=5)

    print(f"\nDetected {len(plays)} candidate play windows (0s - {args.seconds}s):")
    print(f"{'#':>3} | {'Start':>7} | {'End':>7} | {'Dur':>6}")
    print("-" * 32)
    for idx, (s, e) in enumerate(plays, 1):
        print(f"{idx:>3} | {s:>6.1f}s | {e:>6.1f}s | {e - s:>5.1f}s")


if __name__ == "__main__":
    main()
