#!/usr/bin/env python3
"""
Standalone football-aware local Stage 1 detector:
  - Looks for a genuine pre-snap SET (at least 1.0s of low motion)
  - Followed by a sudden BURST (snap)
  - Closes on whistle + 3.0s if heard (bonus trimmer), else motion-calm (35s safety cap)
"""
import argparse, subprocess
import numpy as np
from test_local_snaps import find_game_video, compute_motion_curve


def compute_whistle_ratios(video_path: str, duration_sec: int, sr: int = 16000):
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", video_path, "-t", str(duration_sec),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
    ]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE).stdout
    sig = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    step = sr  # 1-second buckets
    ratios = []
    for i in range(len(sig) // step):
        chunk = sig[i*step:(i+1)*step]
        spec = np.abs(np.fft.rfft(chunk))
        freqs = np.fft.rfftfreq(len(chunk), 1.0 / sr)
        w = np.mean(spec[(freqs >= 2600) & (freqs <= 4000)])
        base = np.mean(spec[(freqs >= 400) & (freqs <= 2200)]) + 1e-6
        ratios.append(float(w / base))
    return np.array(ratios, dtype=np.float32)


def detect_set_snap(diffs, ratios, fps: int = 5, set_thresh: float = 3.2,
                    min_set_sec: float = 1.0, burst_ratio: float = 1.45,
                    min_burst: float = 3.8, pre_roll: float = 2.0,
                    whistle_thresh: float = 2.0, whistle_tail: float = 3.0):
    smooth = np.convolve(diffs, np.ones(fps) / fps, mode="same")
    n_sec = min(int(len(smooth) / fps), len(ratios))
    step_frames = max(1, fps // 2)  # 0.5s resolution
    half_vals = np.array([
        np.mean(smooth[i*step_frames:(i+1)*step_frames])
        for i in range(int(len(smooth) / step_frames))
    ])

    plays = []
    i = 4
    min_set_steps = int(min_set_sec * 2)  # 0.5s per step

    while i < len(half_vals) - 4:
        set_window = half_vals[i - min_set_steps:i]
        curr = float(half_vals[i])
        base = float(np.median(set_window))

        if base <= 3.5 and curr >= max(min_burst, base * burst_ratio):
            snap_sec = i * 0.5
            start_s = max(0.0, snap_sec - pre_roll)

            w_sec = None
            for k in range(int(snap_sec) + 2, min(n_sec, int(snap_sec) + 35)):
                if ratios[k] >= whistle_thresh:
                    w_sec = k
                    break

            if w_sec is not None:
                end_s = min(float(n_sec), w_sec + whistle_tail)
            else:
                end_idx = min(len(half_vals) - 1, i + 70)  # 35s cap
                for j in range(i + 6, min(len(half_vals) - 4, i + 70)):
                    if np.all(half_vals[j:j+4] <= max(2.9, base * 1.2)):
                        end_idx = j + 4
                        break
                end_s = min(float(n_sec), end_idx * 0.5)

            plays.append((round(start_s, 1), round(end_s, 1), w_sec, round(base, 2), round(curr, 2)))
            i = int(end_s * 2) + 2
            continue

        i += 1

    return plays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="/root/filmroom-lite/data/filmroom.db")
    p.add_argument("--game-id", type=int, default=4)
    p.add_argument("--seconds", type=int, default=600)
    args = p.parse_args()

    v = find_game_video(args.db, args.game_id)
    print(f"Scanning SET->SNAP ({args.seconds}s): {v}")
    diffs = compute_motion_curve(v, duration_sec=args.seconds, fps=5)
    ratios = compute_whistle_ratios(v, duration_sec=args.seconds)
    plays = detect_set_snap(diffs, ratios, fps=5)

    print(f"\nDetected {len(plays)} candidate plays (0s - {args.seconds}s):")
    print(f"{'#':>3} | {'Clock':<13} | {'Dur':>6} | {'Set->Snap':<11} | {'Whistle?'}")
    print("-" * 62)
    for idx, (s, e, w, base, curr) in enumerate(plays, 1):
        w_str = f"YES ({w//60}:{w%60:02d})" if w is not None else "no (motion)"
        print(f"{idx:>3} | {int(s)//60}:{int(s)%60:02d} - {int(e)//60}:{int(e)%60:02d} | {e-s:>5.1f}s | {base:.2f}->{curr:.2f} | {w_str}")


if __name__ == "__main__":
    main()
